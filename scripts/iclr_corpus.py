"""Collect each ICLR edition into its own ReviewMap corpus directory."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
from datetime import date
import gzip
import json
from pathlib import Path
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

if __package__:
    from .corpus_adapter import EmptyCorpus, file_sha256, write_corpus
    from .iclr_parse import normalize_forum
    from .iclr_source import iter_forums, profile_for_year, SourceError, YearUnavailable
else:
    from corpus_adapter import EmptyCorpus, file_sha256, write_corpus
    from iclr_parse import normalize_forum
    from iclr_source import iter_forums, profile_for_year, SourceError, YearUnavailable


SNAPSHOT_REPO = 'latkes/ai-research-index-iclr-openreview'
SNAPSHOT_REVISION = '4c9e09931a7814d7500630ffd064b74f1c01bcf3'


def snapshot_source(year):
    url = f'https://huggingface.co/datasets/{SNAPSHOT_REPO}/resolve/{SNAPSHOT_REVISION}/raw/iclr{year}.jsonl'
    return {'kind': 'community-snapshot', 'url': url, 'revision': SNAPSHOT_REVISION}


def snapshot_records(url):
    request = Request(url, headers={'User-Agent': 'ReviewMap/1.0', 'Accept-Encoding': 'identity'})
    try:
        with urlopen(request, timeout=90) as response:
            stream = gzip.GzipFile(fileobj=response) if response.headers.get('Content-Encoding') == 'gzip' else response
            for line in stream:
                if line.strip():
                    yield json.loads(line)
    except HTTPError as exc:
        raise SourceError(f'Snapshot returned HTTP {exc.code} for {url}.') from None
    except (URLError, OSError, ValueError) as exc:
        raise SourceError(f'Could not read snapshot JSONL at {url}: {type(exc).__name__}.') from None


def write_year(output, year, *, limit=None, forum_id=None, notes_file=None, authenticate=False,
               snapshot=False, reviewed_papers=None):
    profile = profile_for_year(year)
    if reviewed_papers is not None and (limit is not None or forum_id is not None):
        raise ValueError('Choose one selection method per edition.')
    options = dict(limit=limit, forum_id=forum_id, notes_file=notes_file, authenticate=authenticate)
    source = {'kind': 'openreview-api', 'base_url': profile.base_url}
    with ExitStack() as stack:
        if snapshot:
            source = snapshot_source(year)
            records = snapshot_records(source['url'])
            stack.callback(records.close)
            options['records'] = records
        elif notes_file:
            source = {'kind': 'notes-export', 'sha256': file_sha256(Path(notes_file))}
        forums = iter_forums(year, **options)
        records = (normalize_forum(year, note) for note in forums)
        provenance = dict(parser='iclr-fields-v3', year_profile=asdict(profile), source=source,
                          forum_id=forum_id, submission_limit=limit)
        try:
            return write_corpus(output / str(year), records, provenance=provenance, reviewed_papers=reviewed_papers)
        except EmptyCorpus as exc:
            raise YearUnavailable(f'{year}: no matching public submissions were returned.') from exc


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest='command', required=True)
    subs.add_parser('years', help='Show configured editions and historical gaps.')
    collect = subs.add_parser('collect', help='Collect public reviews or replay a public notes export.')
    collect.add_argument('--year', required=True, type=int, help='Conference edition or first edition.')
    collect.add_argument('--through', type=int, help='Last edition, inclusive.')
    collect.add_argument('--output', required=True, type=Path, help='Parent of new <year>/ directories.')
    volume = collect.add_mutually_exclusive_group(required=True)
    volume.add_argument('--limit', type=int, help='Maximum submissions per edition.')
    volume.add_argument('--reviewed-papers', type=int, help='Take this many submissions with codable comments in source order.')
    volume.add_argument('--all', action='store_true', help='Read every available public submission.')
    volume.add_argument('--forum-id', help='Collect a single forum from one edition.')
    sources = collect.add_mutually_exclusive_group()
    sources.add_argument('--snapshot', action='store_true', help='Stream a pinned community archive instead of the live API.')
    sources.add_argument('--notes-file', type=Path, help='Read a local OpenReview notes export for one edition.')
    sources.add_argument('--authenticate', action='store_true', help='Use OpenReview credentials for API access.')
    args = cli.parse_args(argv)
    if args.command == 'years':
        for year in range(2013, date.today().year + 2):
            p = profile_for_year(year)
            route = f'v{p.api_version}\t{p.invitation}' if p.availability == 'configured' else '—'
            print(f'{year}\t{p.availability}\t{route}')
        return 0
    end = args.through if args.through is not None else args.year
    if end < args.year or any(n is not None and n < 1 for n in (args.limit, args.reviewed_papers)):
        cli.error('Choose an ascending range and a positive limit.')
    if end != args.year and (args.notes_file or args.forum_id):
        cli.error('--notes-file and --forum-id require one edition.')
    try:
        profile_for_year(args.year)
        profile_for_year(end)
    except ValueError as exc:
        cli.error(str(exc))
    failed = False
    published = 0
    for year in range(args.year, end + 1):
        try:
            report = write_year(args.output, year, limit=args.limit, forum_id=args.forum_id, reviewed_papers=args.reviewed_papers,
                                notes_file=args.notes_file, authenticate=args.authenticate, snapshot=args.snapshot)
            published += 1
            rows = report['rows']
            print(f"{year}: {report['status']}; {rows['papers.jsonl']} papers, "
                  f"{rows['reviews_metadata.jsonl']} reviews, {rows['segmented_comments.jsonl']} comments")
        except YearUnavailable as exc:
            print(f'{year} skipped: {exc}', file=sys.stderr)
            # Skip known historical gaps in a range; an empty response from a
            # configured edition needs attention even when other years succeed.
            if profile_for_year(year).availability != 'no-main-track':
                failed = True
        except (OSError, ValueError) as exc:
            print(f'{year} failed: {exc}', file=sys.stderr)
            failed = True
    return int(failed or not published)


if __name__ == '__main__':
    raise SystemExit(main())
