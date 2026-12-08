"""Validate and unpack the retained evidence without overwriting new results."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import zipfile

ROOT = Path(__file__).resolve().parent


def checked_members(archive, target):
    records = []
    for member in archive.infolist():
        name = PurePosixPath(member.filename)
        if name.is_absolute() or '..' in name.parts or '\\' in member.filename:
            raise ValueError(f'Unsafe archive path: {member.filename}')
        if not name.parts or name.parts[0] not in {'results', 'publication_figures'}:
            raise ValueError(f'Unexpected archive directory: {member.filename}')
        mode = member.external_attr >> 16
        if stat.S_ISLNK(mode):
            raise ValueError(f'Archive symlinks are not supported: {member.filename}')
        destination = target.joinpath(*name.parts)
        if not destination.resolve().is_relative_to(target.resolve()):
            raise ValueError(f'Archive path escapes destination: {member.filename}')
        if not member.is_dir():
            records.append((member, destination))
    return records


def validate_archives():
    index = json.loads((ROOT / 'evidence/INDEX.json').read_text())
    for item in index['archives']:
        path = ROOT / item['file']
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != item['sha256']:
            raise ValueError(f'Checksum mismatch: {item["file"]}')
        with zipfile.ZipFile(path) as archive:
            if len(archive.infolist()) != item['members']:
                raise ValueError(f'Member-count mismatch: {item["file"]}')
            bad = archive.testzip()
            if bad:
                raise ValueError(f'Corrupt archive member: {bad}')
            checked_members(archive, ROOT)
    return index['archives']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Validate archives without extracting')
    parser.add_argument('--overwrite', action='store_true', help='Restore archived files over changed local outputs')
    args = parser.parse_args()
    items = validate_archives()
    if args.check:
        print(f'PASS: {len(items)} archives, {sum(x["members"] for x in items)} members verified.')
        return
    # Preflight all destinations before any writes. Identical files are harmless.
    conflicts = []
    for item in items:
        with zipfile.ZipFile(ROOT / item['file']) as archive:
            for member, destination in checked_members(archive, ROOT):
                if destination.exists() and (not destination.is_file() or destination.read_bytes() != archive.read(member)):
                    conflicts.append(str(destination.relative_to(ROOT)))
    if conflicts and not args.overwrite:
        raise SystemExit('Changed local files were preserved. Use --overwrite only to restore the archived copies:\n' + '\n'.join(conflicts[:20]))
    written = 0
    for item in items:
        with zipfile.ZipFile(ROOT / item['file']) as archive:
            for member, destination in checked_members(archive, ROOT):
                content = archive.read(member)
                if destination.exists() and destination.read_bytes() == content:
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(content)
                written += 1
    print(f'PASS: extracted {written} files; retained evidence is ready.')


if __name__ == '__main__':
    main()
