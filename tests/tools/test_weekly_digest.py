"""Unit tests for the weekly ecosystem digest scripts in ``tools/digest/``.

The digest posts text that a model drafts from pull-request text, which is untrusted.
These tests pin the parts that keep a wrong or injected entry out of a post: the
cleaning of collected text, the mechanical facts, the fail-closed checks, the
mention rules, the posting decision and the settings validation. No test uses
the network; GitHub answers are recorded fixtures or fakes.
"""

from __future__ import annotations

import email.message
import http.client
import io
import itertools
import json
import re
import shutil
import socket
import stat
import sys
import unicodedata
import urllib.parse
import urllib.request
import urllib.response
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

pytest.importorskip('hypothesis')
from hypothesis import example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

_ROOT = Path(__file__).resolve().parents[2]
_DATA = _ROOT / 'tests' / 'data' / 'digest'
sys.path.insert(0, str(_ROOT / 'tools' / 'digest'))

import check  # noqa: E402
import collect  # noqa: E402
import common  # noqa: E402
import draft  # noqa: E402
import facts  # noqa: E402
import post  # noqa: E402
import render  # noqa: E402

SINCE, UNTIL = '2026-09-01T00:00:00Z', '2026-09-30T00:00:00Z'


def _pr(ref='PROTEUS#849', status='merged', author='alice', kind='User', **extra):
    repo = 'FormingWorlds/' + ref.split('#')[0]
    return {
        'ref': ref,
        'repo': repo,
        'number': int(ref.split('#')[1]),
        'url': f'https://github.com/{repo}/pull/{ref.split("#")[1]}',
        'status': status,
        'title': 'Lower the default interior grain size to 1e-3 m',
        'body': 'Settling velocity scales with grain radius squared; 0.1 m was too large.',
        'author': author,
        'author_kind': kind,
        'created_at': '2026-09-05T10:00:00Z',
        'merged_at': '2026-09-06T21:07:16Z' if status == 'merged' else None,
        'size': 10,
        'labels': [],
        'files': [],
        'merge_oid': 'm1',
        'parent_oid': 'p1',
        **extra,
    }


def _release(ref='AGNI@1.13.0', author='bob'):
    return {
        'ref': ref,
        'repo': 'nichollsh/AGNI',
        'tag': ref.split('@')[1],
        'url': 'https://github.com/nichollsh/AGNI/releases/tag/1.13.0',
        'name': 'AGNI v1.13.0',
        'prerelease': False,
        'body': 'Handles unbound atmospheres.',
        'author': author,
        'author_kind': 'User',
        'published_at': '2026-09-29T09:19:58Z',
    }


def _fact(
    fid='F1', pr='PROTEUS#849', key='interior_energetics.grain_size', old='0.1', new='0.001'
):
    return {
        'id': fid,
        'pr': pr,
        'file': facts.CONFIG_SCHEMA,
        'kind': 'config',
        'change': 'default',
        'key': key,
        'old': old,
        'new': new,
    }


def _data(prs=None, releases=None, fact_list=None):
    return {
        'window': {'since': SINCE, 'until': UNTIL, 'backdated': True},
        'repos': ['FormingWorlds/PROTEUS', 'nichollsh/AGNI'],
        'prs': prs if prs is not None else [_pr()],
        'releases': releases if releases is not None else [],
        'facts': fact_list if fact_list is not None else [_fact()],
        'known_keys': [
            'interior_energetics.grain_size',
            'interior_energetics.rfront_loc',
            'T_surf',
        ],
        'bodies_kept': 1,
        'bodies_cut': 0,
    }


def _entry(**over):
    entry = {
        'section': 'results',
        'title': 'Smaller default grain size',
        'text': 'The default grain size is now smaller, so settling is slower.',
        'prs': ['PROTEUS#849'],
        'releases': [],
        'commits': [],
        'facts': ['F1'],
        'logins': ['alice'],
    }
    entry.update(over)
    return entry


def _draft(*entries, empty=False):
    return {'entries': list(entries), 'empty': empty}


# common


def test_parse_time_date_and_zulu():
    """A bare date is 00:00 UTC and a Z time keeps its clock time."""
    assert common.parse_time('2026-09-01') == datetime(2026, 9, 1, tzinfo=timezone.utc)
    assert common.iso(common.parse_time('2026-09-01T12:30:00Z')) == '2026-09-01T12:30:00Z'
    assert common.iso(common.parse_time('2026-09-01T14:30:00+02:00')) == '2026-09-01T12:30:00Z'


@pytest.mark.parametrize(
    ('login', 'kind', 'expected'),
    [
        ('alice', 'User', False),
        ('alice', None, False),
        ('dependabot', 'User', True),
        ('Dependabot', 'User', True),
        ('renovate[bot]', 'User', True),
        ('github-actions', 'Bot', True),
        ('acme', 'Organization', True),
        (None, 'User', True),
    ],
)
def test_is_bot(login, kind, expected):
    """Bots, organisations and deleted accounts are never mentioned; people are."""
    assert common.is_bot(login, kind, ['dependabot']) is expected


def test_repository_settings_are_valid_and_exclude_archived_and_boreas():
    """The committed settings load, list each repository once and leave BOREAS and the archived SOCRATES out."""
    loaded = common.load_settings()
    assert loaded['publish'] is True
    assert len(set(loaded['repos'])) == len(loaded['repos'])
    assert not any('BOREAS' in r or r == 'nichollsh/SOCRATES' for r in loaded['repos'])
    assert loaded['repos'][0] == 'FormingWorlds/PROTEUS'


_VALID = common.load_settings()
_BAD_VALUES = {
    'publish': [1, 'true', 0, None],
    'category': ['', '  ', 3, None],
    'model': ['', None, 5],
    'max_bodies': [-1, 501, 1.5, True, 'ten', float('nan'), float('inf')],
    'body_chars': [0, -5, 20001, 2.0, False, float('nan')],
    'bots': ['dependabot', [1], None],
    'repos': [[], ['PROTEUS'], ['a/b/c'], 'FormingWorlds/PROTEUS', [3]],
    'tracked': [[], {'a/b': 'file'}, {'a/b': [1]}],
    'docs': [
        [],
        'https://x',
        {'FormingWorlds/PROTEUS': 3},
        {'FormingWorlds/PROTEUS': 'http://x'},
        {'FormingWorlds/PROTEUS': 'https://x/'},
        {'FormingWorlds/PROTEUS': 'https://x y'},
        {'FormingWorlds/PROTEUS': 'https://x.y', 'FormingWorlds/JANUS': 'https://x.y/'},
        {'FormingWorlds/Nope': 'https://x.y'},
    ],
}


@pytest.mark.parametrize(('key', 'bad'), [(k, v) for k, vs in _BAD_VALUES.items() for v in vs])
def test_settings_reject_wrong_types_and_ranges(key, bad):
    """Every setting rejects a wrong type, a bool for an int, NaN, inf and an out-of-range value."""
    with pytest.raises(common.DigestError, match=key):
        common.validate_settings({**_VALID, key: bad})


@pytest.mark.parametrize('site', ['https://x.y', 'https://x.y/a/b'])
def test_settings_accept_a_docs_site_with_or_without_a_path(site):
    """A docs site is https with a host, and a path that does not end in a slash."""
    docs = {'FormingWorlds/PROTEUS': site}
    try:
        out = common.validate_settings({**_VALID, 'docs': docs})['docs']
    except common.DigestError as err:
        out = str(err)
    assert out == docs


@pytest.mark.parametrize('key', sorted(_BAD_VALUES))
def test_settings_reject_a_missing_key(key):
    """A setting left out of the file stops the run."""
    with pytest.raises(common.DigestError, match=key):
        common.validate_settings({k: v for k, v in _VALID.items() if k != key})


@given(st.integers(min_value=0, max_value=500), st.integers(min_value=1, max_value=20000))
@settings(max_examples=50, deadline=None)
def test_settings_accept_the_valid_range(max_bodies, body_chars):
    """Every integer inside both ranges is accepted, including the limits."""
    out = common.validate_settings(
        {**_VALID, 'max_bodies': max_bodies, 'body_chars': body_chars}
    )
    assert (out['max_bodies'], out['body_chars']) == (max_bodies, body_chars)


class _Resp:
    def __init__(self, body: bytes):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self.body


def _http_error(code):
    import urllib.error

    return urllib.error.HTTPError('u', code, 'x', {'Retry-After': '0'}, None)


def _urlopen_raises(monkeypatch, exc):
    monkeypatch.setattr(common.OPENER, 'open', lambda r, timeout: (_ for _ in ()).throw(exc))


def test_github_retries_a_rate_limit_then_reads(monkeypatch):
    """A 403 is retried; a 404 gives None; a 500 stops the run."""
    calls = []

    def fake(req, timeout):
        calls.append(req.full_url)
        if len(calls) == 1:
            raise _http_error(403)
        return _Resp(b'text')

    monkeypatch.setattr(common.OPENER, 'open', fake)
    monkeypatch.setattr(common.time, 'sleep', lambda s: None)
    try:
        text = common.GitHub('t').raw_file('a/b', 'x y.toml', 'abc')
    except common.DigestError as err:
        pytest.fail(f'the request did not go through common.OPENER: {err}')
    assert text == 'text'
    assert len(calls) == 2 and 'x%20y.toml?ref=abc' in calls[0]

    _urlopen_raises(monkeypatch, _http_error(404))
    assert common.GitHub('t').raw_file('a/b', 'f', 'r') is None
    _urlopen_raises(monkeypatch, _http_error(500))
    with pytest.raises(common.DigestError, match='500'):
        common.GitHub('t').raw_file('a/b', 'f', 'r')


def test_graphql_error_stops_the_run(monkeypatch):
    """A GraphQL answer with errors raises instead of returning partial data."""
    body = json.dumps({'data': None, 'errors': [{'message': 'boom'}]}).encode()
    monkeypatch.setattr(common.OPENER, 'open', lambda r, timeout: _Resp(body))
    with pytest.raises(common.DigestError, match='boom'):
        common.GitHub('t').graphql('{x}')


# collect


def test_clean_text_removes_links_html_mentions_and_cuts():
    """Link text stays; URLs, images, HTML, comments and every @ go; the result is cut."""
    raw = (
        '<!-- template -->Fixes [the bug](https://evil.example/x) for @alice. '
        '![img](https://i.png) <b>bold</b> see https://x.org/a and www.y.org; ping @org/team'
    )
    out = collect.clean_text(raw, 1000)
    assert out == 'Fixes the bug for alice. bold see and ping org/team'
    assert collect.clean_text(raw, 5) == out[:5]
    assert collect.clean_text(None, 10) == '' and collect.clean_text('abc', 0) == ''


def test_clean_text_ends_a_comment_only_at_its_end():
    """A comment ends only at -->, an unclosed one removes the rest, and <!--> is empty."""
    assert collect.clean_text('<!-- a --!> INJECT -->', 100) == ''
    assert collect.clean_text('shown <!-- hidden rest', 100) == 'shown'
    assert collect.clean_text('<!-->shown<!--->too', 100) == 'shown too'
    assert collect.clean_text('a <!--\nhidden\n--> b <!--\nrest\nmore', 100) == 'a b'


def test_clean_text_removes_every_url_scheme():
    """A scheme with nothing after it, or one other than http and ftp, is removed too."""
    assert collect.clean_text('see https:// and foo://y z', 100) == 'see and z'
    assert collect.clean_text('https:/@/evil.example/x', 100) == ''
    assert collect.clean_text('ht\u200btps://evil.example tail', 100) == 'tail'
    assert collect.clean_text('see www. and www.x', 100) == 'see and'
    assert (
        collect.clean_text('ht\u200btps:\u200b//evil.example tail www\u200b.evil x', 100)
        == 'tail x'
    )
    assert collect.clean_text('go xwww.evil.com now WWW.EVIL.COM', 100) == 'go now'
    assert collect.clean_text('a\u200bb\x00c\U000e0041d\U000e0002e\nf', 100) == 'abcde f'


def test_clean_text_keeps_text_after_a_less_than_sign():
    """A < or > that is not part of a tag goes, and the text around it stays."""
    assert collect.clean_text('T < 300 K and a -> b', 100) == 'T 300 K and a - b'
    assert collect.clean_text('<!DOCTYPE html><?xml v?><B>x</B>', 100) == 'x'
    assert collect.clean_text('<a <b>x', 100) == 'a x'
    assert collect.clean_text('a<b>c x<3', 100) == 'a c x 3'
    assert collect.clean_text('a<3 and b>2 <\u00e9>x', 100) == 'a 3 and b 2 \u00e9 x'
    assert (
        collect.clean_text('see now. Note: ok a//b my www site', 100)
        == 'see now. Note: ok a//b my www site'
    )
    out = collect.clean_text('T < 300 K ' + 'word ' * 5000 + 'tail', 20000)
    assert out == 'T 300 K ' + ' '.join(['word'] * 3998)


def test_clean_text_cuts_the_raw_text_first():
    """Only the first 20000 raw characters are read; a cut at any place in markup leaks nothing."""
    assert collect.clean_text('a' * 20000 + 'tail', 20100) == 'a' * 20000
    tails = [
        '[click](https://evil.example/x)',
        'https://evil.example/x',
        '<img src=x>',
        '@alice',
        '<!-- hidden -->',
    ]
    for tail in tails:
        for k in range(len(tail) + 2):
            out = collect.clean_text('a' * (20000 - k) + ' ' + tail, 20000)
            assert out.startswith('a' * (20000 - k)), (tail, k)
            assert '://' not in out and '@' not in out and '<' not in out, (tail, k, out[-20:])
            assert 'evil' not in out and 'hidden' not in out, (tail, k, out[-20:])


HOSTILE = '@<>:/.w[]()!- a\n\t\x00\u200b\U000e0041\U000e0002'
PLAIN = 'aT3K .-\n\r'


@given(
    st.one_of(
        st.text(max_size=400), st.text(HOSTILE, max_size=400), st.text(PLAIN, max_size=400)
    ),
    st.integers(min_value=0, max_value=300),
)
@settings(max_examples=300, deadline=None)
def test_clean_text_contract(text, limit):
    """Every output meets the contract; text with no markup character stays as it is."""
    out = collect.clean_text(text, limit)
    assert '<' not in out
    assert '>' not in out
    assert '@' not in out
    assert '://' not in out
    assert 'www.' not in out
    assert not [
        c
        for c in out
        if unicodedata.category(c) in ('Cf', 'Cc') or 0xE0000 <= ord(c) <= 0xE007F
    ]
    assert len(out) <= limit
    if set(text) <= set(PLAIN):
        assert out == ' '.join(text.split())[:limit]


def test_resolve_window_rules():
    """Inputs make a back-dated window; else the last post's end; else 7 days."""
    now = datetime(2026, 11, 23, 22, 23, tzinfo=timezone.utc)
    got = collect.resolve_window('2026-09-01', '2026-09-30', None, now)
    assert got == {'since': SINCE, 'until': UNTIL, 'backdated': True}
    got = collect.resolve_window(None, None, {'until': '2026-11-16T22:30:00Z'}, now)
    assert got == {
        'since': '2026-11-16T22:30:00Z',
        'until': '2026-11-23T22:23:00Z',
        'backdated': False,
    }
    got = collect.resolve_window(None, None, None, now)
    assert got['since'] == '2026-11-16T22:23:00Z' and not got['backdated']
    got = collect.resolve_window(None, '2026-10-01', {'until': '2026-09-01T00:00:00Z'}, now)
    assert got['since'] == '2026-09-24T00:00:00Z' and got['backdated']
    with pytest.raises(common.DigestError, match='empty window'):
        collect.resolve_window('2026-09-30', '2026-09-30', None, now)


def _node(merged=None, created='2026-09-02T00:00:00Z', draft=False):
    return {
        'number': 7,
        'url': 'u',
        'title': 't',
        'body': 'b',
        'isDraft': draft,
        'state': 'MERGED' if merged else 'OPEN',
        'createdAt': created,
        'mergedAt': merged,
        'updatedAt': '2026-10-01T00:00:00Z',
        'additions': 3,
        'deletions': 4,
        'author': {'login': 'alice', '__typename': 'User'},
        'authorAssociation': 'MEMBER',
        'labels': {'nodes': []},
        'files': {'nodes': [{'path': 'a.py', 'changeType': 'MODIFIED'}]},
        'mergeCommit': {'oid': 'm', 'parents': {'nodes': [{'oid': 'p'}]}} if merged else None,
    }


@pytest.mark.parametrize(
    ('node', 'status'),
    [
        (_node(merged=SINCE), 'merged'),
        (_node(merged='2026-09-29T23:59:59Z'), 'merged'),
        (_node(merged='2026-08-31T23:59:59Z'), None),
        (_node(merged=UNTIL), 'open'),
        (_node(merged='2026-10-13T00:00:00Z'), 'open'),
        (_node(), 'open'),
        (_node(draft=True), None),
        (_node(created=UNTIL), None),
    ],
)
def test_pr_record_window_edges(node, status):
    """Merged in [since, until) is merged; open at until and not draft is open; else dropped."""
    rec = collect.pr_record('FormingWorlds/PROTEUS', node, SINCE, UNTIL)
    assert (rec['status'] if rec else None) == status
    if status == 'merged':
        assert (rec['merge_oid'], rec['parent_oid'], rec['size']) == ('m', 'p', 7)
    if status == 'open':
        assert rec['merged_at'] is None and rec['merge_oid'] is None


def test_release_record_window_and_draft():
    """Only a published, non-draft release inside the window is kept."""
    node = {
        'tagName': '1.13.0',
        'name': None,
        'url': 'u',
        'publishedAt': '2026-09-29T09:19:58Z',
        'isDraft': False,
        'isPrerelease': False,
        'description': 'd',
        'author': {'login': 'bob', '__typename': 'User'},
    }
    rec = collect.release_record('nichollsh/AGNI', node, SINCE, UNTIL)
    assert (rec['ref'], rec['name']) == ('AGNI@1.13.0', '1.13.0')
    assert (
        collect.release_record('nichollsh/AGNI', {**node, 'isDraft': True}, SINCE, UNTIL)
        is None
    )
    assert (
        collect.release_record('nichollsh/AGNI', {**node, 'publishedAt': UNTIL}, SINCE, UNTIL)
        is None
    )
    assert (
        collect.release_record('nichollsh/AGNI', {**node, 'publishedAt': None}, SINCE, UNTIL)
        is None
    )


class _FakeGH:
    """Answers GraphQL queries from a list of pages and files from a dict."""

    def __init__(self, pages=(), files=None, commit_files=None, rest=None, zips=None):
        self.pages, self.files, self.queries = list(pages), files or {}, []
        self.commit_map, self.asked = commit_files or {}, []
        self.rest, self.zips, self.got = rest or {}, zips or {}, []

    def get_json(self, url):
        self.got.append(url)
        return self.rest.get(url)

    def artifact_json(self, artifact, member):
        return self.zips.get((artifact['id'], member))

    def graphql(self, query, **variables):
        self.queries.append(variables)
        return self.pages.pop(0)

    def raw_file(self, repo, path, ref):
        return self.files.get((repo, path, ref))

    def commit_files(self, repo, oid):
        self.asked.append((repo, oid))
        return self.commit_map.get(oid, [])


def _janus():
    page = json.loads((_DATA / 'janus_page.json').read_text())
    page['repository']['pullRequests']['pageInfo'] = {'hasNextPage': False, 'endCursor': None}
    return page


def test_collect_repo_reads_a_recorded_page():
    """The recorded JANUS page gives the merged PR of the window, the open PRs and the release."""
    window = {'since': '2026-11-01T00:00:00Z', 'until': '2026-11-17T12:00:00Z'}
    prs, rels = collect.collect_repo(_FakeGH([_janus()]), 'FormingWorlds/JANUS', window)
    assert [(p['ref'], p['status']) for p in prs] == [('JANUS#103', 'merged')]
    assert [r['ref'] for r in rels] == ['JANUS@26.11.05']
    later = {'since': '2026-11-01T00:00:00Z', 'until': '2026-11-18T00:00:00Z'}
    prs, _ = collect.collect_repo(_FakeGH([_janus()]), 'FormingWorlds/JANUS', later)
    assert {p['ref']: p['status'] for p in prs} == {
        'JANUS#105': 'open',
        'JANUS#104': 'open',
        'JANUS#103': 'merged',
    }


def test_collect_repo_pages_until_older_than_the_window():
    """A full page whose oldest PR is in the window asks for the next page; an older one stops."""
    first = _janus()
    first['repository']['pullRequests']['pageInfo'] = {'hasNextPage': True, 'endCursor': 'c1'}
    second = _janus()
    second['repository']['pullRequests']['nodes'] = []
    gh = _FakeGH([first, second])
    collect.collect_repo(
        gh,
        'FormingWorlds/JANUS',
        {'since': '2026-11-01T00:00:00Z', 'until': '2026-11-18T00:00:00Z'},
    )
    assert [q['cursor'] for q in gh.queries] == [None, 'c1']
    gh = _FakeGH([_janus()])
    gh.pages[0]['repository']['pullRequests']['pageInfo'] = {
        'hasNextPage': True,
        'endCursor': 'c1',
    }
    collect.collect_repo(
        gh,
        'FormingWorlds/JANUS',
        {'since': '2026-11-15T00:00:00Z', 'until': '2026-11-18T00:00:00Z'},
    )
    assert len(gh.queries) == 1


@pytest.mark.parametrize('flag', ['isPrivate', 'isArchived'])
def test_collect_repo_stops_on_a_private_or_archived_repository(flag):
    """A repository that is not public and active stops the run."""
    page = _janus()
    page['repository'][flag] = True
    with pytest.raises(common.DigestError, match='not a public, active'):
        collect.collect_repo(
            _FakeGH([page]), 'FormingWorlds/JANUS', {'since': SINCE, 'until': UNTIL}
        )
    with pytest.raises(common.DigestError):
        collect.collect_repo(
            _FakeGH([{'repository': None}]), 'a/b', {'since': SINCE, 'until': UNTIL}
        )


def test_add_bodies_keeps_the_largest_and_every_release():
    """Bodies stay for the largest PRs and for releases; the other PRs give titles only."""
    prs = [dict(_pr(f'PROTEUS#{n}', size=n), raw_body=f'body @x {n}') for n in (1, 5, 3)]
    rels = [dict(_release(), raw_body='rel https://u body')]
    out = collect.add_bodies(prs, rels, 2, 100)
    assert out == {'bodies_kept': 2, 'bodies_cut': 1}
    assert {p['ref']: p['body'] for p in prs} == {
        'PROTEUS#1': '',
        'PROTEUS#5': 'body x 5',
        'PROTEUS#3': 'body x 3',
    }
    assert rels[0]['body'] == 'rel body' and 'raw_body' not in rels[0]


def test_collect_refuses_two_repositories_with_one_name():
    """Two repositories with the same name would make references ambiguous."""
    with pytest.raises(common.DigestError, match='share a name'):
        collect.collect(_FakeGH(), {**_VALID, 'repos': ['a/SOCRATES', 'b/SOCRATES']}, {})


_CATS = {
    'repository': {
        'id': 'R',
        'discussionCategories': {'nodes': [{'id': 'C1', 'slug': 'weekly-digest'}]},
    }
}


def _post(
    author='github-actions',
    kind='Bot',
    state='{"until":"2026-11-16T22:30:00Z","announced_open":["X#1"]}',
):
    return {
        'url': 'https://d/1',
        'createdAt': 'c',
        'body': f'text\n<!-- weekly-digest-state {state} -->',
        'author': {'login': author, '__typename': kind},
    }


def test_previous_state_trusts_only_the_workflow_bot():
    """A marker in a post by a person is skipped; the newest bot post gives the state."""
    posts = {
        'repository': {
            'discussions': {
                'nodes': [
                    _post(
                        author='mallory', kind='User', state='{"until":"2020-01-01T00:00:00Z"}'
                    ),
                    _post(),
                ]
            }
        }
    }
    state = collect.previous_state(
        _FakeGH([_CATS, posts]), 'FormingWorlds/PROTEUS', 'weekly-digest'
    )
    assert state['until'] == '2026-11-16T22:30:00Z' and state['url'] == 'https://d/1'
    end = {'hasNextPage': False, 'endCursor': None}
    posts = {'repository': {'discussions': {'nodes': [_post(kind='User')], 'pageInfo': end}}}
    assert (
        collect.previous_state(
            _FakeGH([_CATS, posts]), 'FormingWorlds/PROTEUS', 'weekly-digest'
        )
        is None
    )
    none = {'repository': {'id': 'R', 'discussionCategories': {'nodes': []}}}
    assert (
        collect.previous_state(_FakeGH([none]), 'FormingWorlds/PROTEUS', 'weekly-digest')
        is None
    )


# facts


def _schema(**fields):
    return json.dumps({'fields': [{'path': k, **v} for k, v in fields.items()]})


def test_config_schema_diff_kinds():
    """Added, removed, default, choices, bounds and description changes each give one fact."""
    old = _schema(
        a={'default': '1'}, b={'default': '2', 'choices': ['x']}, gone={'default': '0'}
    )
    new = _schema(
        a={'default': '1', 'description': 'new'},
        b={'default': '3', 'choices': ['x', 'y']},
        c={'default': '5'},
    )
    got = [
        (f['change'], f['key'], f['old'], f['new'])
        for f in facts.diff_file(facts.CONFIG_SCHEMA, old, new)
    ]
    assert got == [
        ('description', 'a', None, 'new'),
        ('default', 'b', '2', '3'),
        ('choices', 'b', ['x'], ['x', 'y']),
        ('added', 'c', None, '5'),
        ('removed', 'gone', '0', None),
    ]
    assert facts.diff_file(facts.CONFIG_SCHEMA, old, old) == []


def test_september_schema_changes_are_recovered():
    """The recorded schemas of PROTEUS 849, 918, 848 and 858 give the facts of the September rows."""
    pairs = json.loads((_DATA / 'september_schema.json').read_text())

    def run(ref):
        return [
            (f['change'], f['key'], f['old'], f['new'])
            for f in facts.diff_file(
                facts.CONFIG_SCHEMA,
                json.dumps(pairs[ref]['old']),
                json.dumps(pairs[ref]['new']),
            )
        ]

    assert run('PROTEUS#849') == [('default', 'interior_energetics.grain_size', '0.1', '0.001')]
    assert ('default', 'interior_energetics.rfront_loc', '0.5', '0.4') in run('PROTEUS#918')
    assert run('PROTEUS#848') == [
        ('added', 'interior_energetics.aragog.separation_viscosity', None, '"mixture"')
    ]
    assert [c[:2] for c in run('PROTEUS#858')] == [
        ('description', 'interior_energetics.aragog.phi_step_cap')
    ]


def test_output_schema_diff_reads_columns_and_units():
    """A new helpfile column and a unit change are facts; producers are ignored."""
    old = json.dumps({'keys': [{'name': 'T_surf', 'unit': 'K', 'producers': [1]}]})
    new = json.dumps(
        {
            'keys': [
                {'name': 'T_surf', 'unit': 'C', 'producers': [2]},
                {'name': 'R_sat', 'unit': 'm'},
            ]
        }
    )
    got = {(f['change'], f['key']) for f in facts.diff_file(facts.OUTPUT_SCHEMA, old, new)}
    assert got == {('unit', 'T_surf'), ('added', 'R_sat')}


def test_pyproject_floors_extras_and_module_pins():
    """Runtime floors, extras and PROTEUS module pins are compared per package."""
    old = '[project]\ndependencies = ["fwl-zalmoxis>=26.07.17", "numpy"]\n[project.optional-dependencies]\nvulcan = ["fwl-vulcan>=1"]\n[tool.proteus.modules.agni]\nref = "aaa"\n'
    new = '[project]\ndependencies = ["fwl-zalmoxis>=26.09.21", "numpy", "scipy[all] >= 1.0 ; python_version>\'3\'"]\n[project.optional-dependencies]\nvulcan = ["fwl-vulcan>=2"]\n[tool.proteus.modules.agni]\nref = "bbb"\n'
    got = {
        (f['change'], f['key'], f['old'], f['new'])
        for f in facts.diff_file('pyproject.toml', old, new)
    }
    assert got == {
        ('value', 'dependencies:fwl-zalmoxis', '>=26.07.17', '>=26.09.21'),
        ('added', 'dependencies:scipy', None, ">= 1.0 ; python_version>'3'"),
        ('value', 'extra vulcan:fwl-vulcan', '>=1', '>=2'),
        ('value', 'tool.proteus.modules.agni.ref', 'aaa', 'bbb'),
    }


def test_julia_compat_and_default_toml():
    """Julia compat bounds and nested default TOML values are compared; a missing file is empty."""
    got = facts.diff_file(
        'Project.toml', '[compat]\nJulia = "1.11"\n', '[compat]\nJulia = "1.13"\n'
    )
    assert [(f['key'], f['old'], f['new']) for f in got] == [('compat:Julia', '1.11', '1.13')]
    got = facts.diff_file(
        'input/default.toml', '[a]\n[a.b]\nc = 1\n', '[a]\n[a.b]\nc = 2\nd = 3\n'
    )
    assert {(f['change'], f['key']) for f in got} == {('value', 'a.b.c'), ('added', 'a.b.d')}
    assert [
        f['change'] for f in facts.diff_file('Project.toml', None, '[compat]\nX = "1"\n')
    ] == ['added']
    assert facts.diff_file('pyproject.toml', None, None) == []


def test_long_values_are_cut():
    """A description longer than the limit is cut and marked."""
    long_text = 'x' * (facts.DESCRIPTION_CHARS + 10)
    got = facts.diff_file(
        facts.CONFIG_SCHEMA,
        _schema(a={'description': 'short'}),
        _schema(a={'description': long_text}),
    )
    assert (
        got[0]['new'].endswith(' [cut]') and len(got[0]['new']) == facts.DESCRIPTION_CHARS + 6
    )


def test_group_facts_merges_large_sets_only():
    """More than the limit of additions in one file become one fact with all keys; fewer stay."""
    many = [
        {
            'file': 'f',
            'kind': 'config',
            'change': 'added',
            'key': f'orbit.solver.k{i}',
            'old': None,
            'new': i,
        }
        for i in range(9)
    ]
    other = {'file': 'f', 'kind': 'config', 'change': 'default', 'key': 'z', 'old': 1, 'new': 2}
    out = facts.group_facts(many + [other], limit=8)
    grouped = [f for f in out if f.get('members')]
    assert len(out) == 2 and len(grouped) == 1
    assert grouped[0]['key'] == 'orbit.solver' and grouped[0]['members'] == [
        f['key'] for f in many
    ]
    assert grouped[0]['new'].startswith('9 keys added: orbit.solver.k0')
    assert facts.group_facts(many[:8], limit=8) == many[:8]
    mixed = [dict(m, key=k) for m, k in zip(many, ['a.x', 'b.y'] * 5)]
    assert facts.group_facts(mixed, limit=8)[0]['key'] == 'f'


def test_attach_facts_reads_only_merged_prs_that_touch_tracked_files():
    """Facts come from the parent and merge commit of merged PRs that change a tracked file."""
    touch = _pr(
        'PROTEUS#1', files=['pyproject.toml', 'src/x.py'], merge_oid='m', parent_oid='p'
    )
    skip_files = _pr('PROTEUS#2', files=['src/x.py'])
    skip_open = _pr('PROTEUS#3', status='open', files=['pyproject.toml'], parent_oid=None)
    gh = _FakeGH(
        files={
            (
                'FormingWorlds/PROTEUS',
                'pyproject.toml',
                'p',
            ): '[project]\ndependencies = ["a>=1"]\n',
            (
                'FormingWorlds/PROTEUS',
                'pyproject.toml',
                'm',
            ): '[project]\ndependencies = ["a>=2"]\n',
            ('FormingWorlds/PROTEUS', facts.CONFIG_SCHEMA, None): _schema(
                **{'a.grain_size': {}, 'plain': {}}
            ),
        }
    )
    data = {'prs': [touch, skip_files, skip_open]}
    facts.attach_facts(gh, data, {'tracked': {'FormingWorlds/PROTEUS': [facts.CONFIG_SCHEMA]}})
    assert [(f['id'], f['pr'], f['key']) for f in data['facts']] == [
        ('F1', 'PROTEUS#1', 'dependencies:a')
    ]
    assert data['known_keys'] == ['a.grain_size']


# check


def test_a_valid_draft_passes():
    """A draft whose every reference, login, number and key comes from the data has no failure."""
    assert check.check(_data(), _draft(_entry())) == []


@pytest.mark.parametrize(
    ('change', 'message'),
    [
        ({'prs': ['PROTEUS#9999']}, 'PR PROTEUS#9999 is not in the collected set'),
        ({'releases': ['AGNI@9.9.9']}, 'release AGNI@9.9.9 is not in the collected set'),
        ({'facts': ['F1', 'F77']}, 'fact F77 is not in the collected set'),
        ({'logins': ['mallory']}, 'login mallory is not an author'),
        ({'prs': [], 'facts': []}, 'cites no pull request, release or commit'),
        ({'facts': []}, 'a results entry cites no fact or release'),
        ({'text': 'See https://evil.example now.'}, 'text holds a URL'),
        ({'text': 'See www.evil.example now.'}, 'text holds a URL'),
        ({'text': 'Thanks to @alice.'}, 'text holds an @'),
        ({'text': 'A <img src=x> tag.'}, 'text holds HTML'),
        ({'text': 'A [link](x) here.'}, 'text holds a markdown link'),
        ({'text': 'Merged in PROTEUS#849.'}, 'text holds a # reference'),
        ({'text': 'Use `code` here.'}, 'text holds a backtick'),
        ({'title': 'Grain size @bob'}, 'text holds an @'),
        ({'text': 'The grain size is now 0.05 m.'}, 'number 0.05 is in no cited source'),
        ({'text': 'The rfront_loc moved too.'}, 'key rfront_loc is in no cited fact'),
        (
            {'text': 'interior_energetics.rfront_loc moved.'},
            'key interior_energetics.rfront_loc',
        ),
        ({'text': 'T_surf is lower.'}, 'key t_surf is in no cited fact'),
        ({'section': 'open'}, 'is merged, not allowed in section open'),
    ],
)
def test_check_fails_closed(change, message):
    """Each invented or unsafe item in a draft is a failure that names the cause."""
    fails = check.check(_data(), _draft(_entry(**change)))
    assert any(message in f for f in fails), fails


def test_check_accepts_numbers_and_keys_from_cited_sources():
    """A number written another way, a version after a v and a key of a cited fact pass."""
    data = _data(releases=[_release()])
    entry = _entry(
        text='The grain size is now 1e-3 instead of 0.10; grain_size and interior_energetics.grain_size changed with AGNI 1.13.0.',
        releases=['AGNI@1.13.0'],
        logins=['alice', 'bob'],
    )
    assert check.check(data, _draft(entry)) == []


def test_check_section_rules_for_open_prs_and_releases():
    """Open PRs belong in open only; a release cannot be in open; a fact needs its PR cited."""
    data = _data(
        prs=[_pr(), _pr('PROTEUS#900', status='open', author='carol')], releases=[_release()]
    )
    fails = check.check(
        data,
        _draft(_entry(section='capabilities', prs=['PROTEUS#900'], facts=[], logins=['carol'])),
    )
    assert any('PROTEUS#900 is open' in f for f in fails)
    fails = check.check(
        data,
        _draft(
            _entry(
                section='open',
                prs=['PROTEUS#900'],
                releases=['AGNI@1.13.0'],
                facts=[],
                logins=[],
            )
        ),
    )
    assert any('a release in section open' in f for f in fails)
    ok = _entry(
        section='open', prs=['PROTEUS#900'], facts=[], logins=['carol'], text='Needs review.'
    )
    assert check.check(data, _draft(ok)) == []
    fails = check.check(
        data, _draft(_entry(prs=['PROTEUS#900'], section='open', facts=['F1'], logins=[]))
    )
    assert any('fact F1 belongs to PROTEUS#849, not cited' in f for f in fails)


@pytest.mark.parametrize(
    ('prs', 'releases', 'message'),
    [
        (['PROTEUS#849'], [], 'PROTEUS#849 is merged, not allowed in section design'),
        (['PROTEUS#900'], ['AGNI@1.13.0'], 'a release in section design'),
    ],
)
def test_check_design_takes_only_open_prs(prs, releases, message):
    """The design section is open work: a merged PR or a release in it fails."""
    data = _data(
        prs=[_pr(), _pr('PROTEUS#900', status='open', author='carol')], releases=[_release()]
    )
    entry = _entry(section='design', prs=prs, releases=releases, facts=[], logins=[])
    assert any(message in f for f in check.check(data, _draft(entry)))


def test_check_design_accepts_an_open_pr():
    """An open PR in the design section passes."""
    data = _data(prs=[_pr(), _pr('PROTEUS#900', status='open', author='carol')])
    entry = _entry(
        section='design',
        prs=['PROTEUS#900'],
        facts=[],
        logins=['carol'],
        text='A new coupling.',
    )
    assert check.check(data, _draft(entry)) == []


def test_prompt_names_open_work_for_design():
    """The prompt keeps design for open PRs and merged design changes in the change sections."""
    prompt = (_ROOT / 'tools' / 'digest' / 'prompt.md').read_text()
    assert (
        prompt.count(
            '- `design`: open pull requests that change an interface between modules, a default, '
            'a coupling choice or a dependency, for maintainers to check against their own plans.'
        )
        == 1
    )
    assert (
        prompt.count(
            'Cite only open pull requests in `design` and `open`, and only merged pull requests or '
            'releases in the other sections. A merged design change goes to `results`, '
            '`capabilities`, `install` or `data`.'
        )
        == 1
    )


def test_check_grouped_fact_members_count_as_cited_keys():
    """A key listed in a grouped fact may be named in the text."""
    grouped = {
        **_fact('F2', key='orbit.solver', old=None, new='9 keys added'),
        'change': 'added',
        'members': ['orbit.solver.max_rel_de'],
    }
    data = _data(fact_list=[_fact(), grouped])
    data['known_keys'].append('orbit.solver.max_rel_de')
    entry = _entry(section='capabilities', facts=['F2'], text='New max_rel_de limit.')
    assert check.check(data, _draft(entry)) == []
    data['facts'][1]['members'] = []
    assert check.check(data, _draft(entry)) != []


def test_check_empty_flag_and_missing_entries():
    """The empty flag must match the window, and a non-empty window needs entries."""
    assert 'does not match' in check.check(_data(), _draft(empty=True))[0]
    assert 'no entries' in check.check(_data(), _draft())[0]
    quiet = _data(prs=[_pr(status='open')], fact_list=[])
    assert check.check(quiet, _draft(empty=True)) == []
    assert 'does not match' in check.check(quiet, _draft(_entry()))[0]


def test_check_main_exit_code(tmp_path, capsys):
    """The command exits 1 and lists the failure on a bad draft, 0 on a good one."""
    src, bad, good = tmp_path / 'c.json', tmp_path / 'bad.json', tmp_path / 'good.json'
    src.write_text(json.dumps(_data()))
    bad.write_text(json.dumps(_draft(_entry(prs=['PROTEUS#1']))))
    good.write_text(json.dumps(_draft(_entry())))
    assert check.main([str(src), str(bad)]) == 1
    assert 'FAIL' in capsys.readouterr().out
    assert check.main([str(src), str(good)]) == 0


def test_check_main_counts_one_failure_in_the_singular(tmp_path, capsys):
    """The count line of a draft with 1 failure in 1 entry reads with singular nouns."""
    src, bad = tmp_path / 'c.json', tmp_path / 'bad.json'
    src.write_text(json.dumps(_data()))
    bad.write_text(json.dumps(_draft(_entry(title='x' * 400))))
    assert check.main([str(src), str(bad)]) == 1
    assert capsys.readouterr().out.splitlines()[-1] == '1 failure and 0 warnings in 1 entry'


@given(st.text(min_size=1, max_size=60))
@settings(max_examples=150, deadline=None)
def test_any_text_with_a_url_or_mention_fails(noise):
    """Text that holds a URL or an @ never passes, whatever surrounds it."""
    for bad in (f'{noise} https://x.y {noise}', f'{noise}@{noise}'):
        assert check.check(_data(), _draft(_entry(text=bad))) != []


# render


@pytest.mark.parametrize(
    ('fact', 'line'),
    [
        (_fact(), '`interior_energetics.grain_size`: `0.1` → `0.001`'),
        (
            {**_fact(), 'change': 'added', 'old': None, 'new': '"mixture"'},
            '`interior_energetics.grain_size` added, default `"mixture"`',
        ),
        (
            {**_fact(), 'change': 'added', 'old': None, 'new': None},
            '`interior_energetics.grain_size` added',
        ),
        ({**_fact(), 'change': 'removed'}, '`interior_energetics.grain_size` removed'),
        (
            {**_fact(), 'change': 'description'},
            '`interior_energetics.grain_size`: description changed',
        ),
        (
            {**_fact(), 'change': 'choices', 'old': 'a|b', 'new': 'a`c'},
            '`interior_energetics.grain_size` choices: `a b` → `a c`',
        ),
        (
            {**_fact(key=facts.CONFIG_SCHEMA), 'change': 'added', 'members': ['a', 'b']},
            '2 keys added in `config_schema.json`',
        ),
        (
            {**_fact(key='orbit.solver'), 'change': 'added', 'members': ['a', 'b', 'c']},
            '3 keys added in `orbit.solver`',
        ),
    ],
)
def test_fact_line(fact, line):
    """Each kind of fact is printed in words, with pipes and backticks removed from values."""
    assert render.fact_line(fact) == line


def test_facts_text_dedupes_and_caps():
    """Equal lines from two PRs print once; more than the cap end in a count."""
    same = [_fact('F1'), _fact('F2', pr='PROTEUS#2')]
    assert render.facts_text(same) == '`interior_energetics.grain_size`: `0.1` → `0.001`'
    many = [_fact(f'F{i}', key=f'k{i}') for i in range(render.MAX_FACTS + 2)]
    assert render.facts_text(many).endswith('; and 2 more')


def test_plain_replaces_dashes_pipes_and_breaks():
    """Model text loses em and en dashes, pipes and line breaks."""
    assert render.plain('A \u2014 B\u2013C | D\n\nE') == 'A, B, C / D E'


def _render(draft_doc, data=None, live=False, bots=('dependabot',)):
    return render.render_body(data or _data(), draft_doc, live, 'https://run', list(bots))


def test_render_results_table_and_summary():
    """A results entry is a table row with the setting change, date, link and author profile."""
    body, state = _render(_draft(_entry()))
    assert '**Dry run: not posted.' in body
    row = next(
        line for line in body.splitlines() if line.startswith('| Smaller default grain size')
    )
    assert '`interior_energetics.grain_size`: `0.1` → `0.001`.' in row
    assert row.endswith(
        '| 6 Sep | [PROTEUS#849](https://github.com/FormingWorlds/PROTEUS/pull/849), by [alice](https://github.com/alice) |'
    )
    assert (
        'between 1 and 29 September 2026 (UTC 2026-09-01T00:00:00Z to 2026-09-30T00:00:00Z)'
        in body
    )
    assert '[Workflow run](https://run)' in body
    assert body.rstrip().endswith(
        '<!-- weekly-digest-state {"until":"2026-09-30T00:00:00Z","run_id":""} -->'
    )
    assert state == {'until': UNTIL, 'run_id': ''}


def test_render_links_every_author_and_never_bots():
    """Live and dry: every name of a person is a profile link, a bot a code span, and nobody is mentioned."""
    data = _data(
        prs=[
            _pr(),
            _pr('PROTEUS#850', author='alice'),
            _pr('PROTEUS#851', author='dependabot', kind='Bot'),
        ],
        fact_list=[],
    )
    entries = [
        _entry(section='capabilities', facts=[], title='A'),
        _entry(section='install', facts=[], prs=['PROTEUS#850'], title='B'),
        _entry(
            section='install', facts=[], prs=['PROTEUS#851'], title='C', logins=['dependabot']
        ),
    ]
    for live in (True, False):
        body, _ = _render(_draft(*entries), data, live=live)
        assert (
            body.count('by [alice](https://github.com/alice)') == 2
            and 'by `dependabot`' in body
        )
        assert '@' not in body and ('Dry run' in body) is not live


def test_render_open_entry_links_every_author():
    """An entry of open pull requests links each author to the profile."""
    prs = [
        _pr(),
        _pr('PROTEUS#900', status='open', author='carol'),
        _pr('PROTEUS#901', status='open', author='dan'),
        _pr('PROTEUS#902', status='open', author='erin'),
    ]
    data = _data(prs=prs)
    entries = [
        _entry(),
        _entry(
            section='open',
            prs=['PROTEUS#900', 'PROTEUS#901'],
            facts=[],
            logins=['carol', 'dan'],
            title='O',
        ),
    ]
    body, _ = _render(_draft(*entries), data, live=True)
    assert 'by [carol](https://github.com/carol), [dan](https://github.com/dan)' in body


def test_render_quiet_week():
    """An empty window renders the short note and no section."""
    body, _ = _render(_draft(empty=True), _data(prs=[], fact_list=[]))
    assert 'Quiet week: no pull request was merged' in body and '## ' not in body


def test_render_main_writes_both_files(tmp_path):
    """The command writes the readable markdown and the post JSON with the same body."""
    src, dr = tmp_path / 'c.json', tmp_path / 'd.json'
    src.write_text(json.dumps(_data()))
    dr.write_text(json.dumps(_draft(_entry())))
    assert (
        render.main([str(src), str(dr), str(tmp_path / 'out'), '--live', '--run-url', 'R']) == 0
    )
    doc = json.loads((tmp_path / 'out' / 'digest.json').read_text())
    assert doc['title'] == 'PROTEUS weekly digest, 29 September 2026'
    assert (tmp_path / 'out' / 'digest.md').read_text() == f'# {doc["title"]}\n\n{doc["body"]}'
    assert '[alice](https://github.com/alice)' in doc['body'] and '@' not in doc['body']


# draft


def test_model_input_has_no_urls_or_commit_ids():
    """The model sees references, text and facts, never URLs, commits or the window flags."""
    text = json.dumps(draft.model_input(_data(releases=[_release()])))
    assert 'https://' not in text and '"m1"' not in text and 'backdated' not in text
    assert '"ref": "PROTEUS#849"' in text and '"id": "F1"' in text


def test_prompt_puts_instruction_and_data_together():
    """The instruction and the JSON data go in one stdin text."""
    prompt = draft.build_prompt(_data())
    assert prompt.startswith((_ROOT / 'tools' / 'digest' / 'prompt.md').read_text())
    assert '```json\n{"window": {"since": "2026-09-01T00:00:00Z"' in prompt


def _fake_cli(tmp_path, outputs, rc=0):
    """A stand-in for the CLI that answers each call with the next output and logs its stdin."""
    state = tmp_path / 'calls'
    script = tmp_path / 'claude'
    answers = tmp_path / 'answers.json'
    answers.write_text(json.dumps(outputs))
    script.write_text(
        f'#!{sys.executable}\n'
        'import json, sys, pathlib\n'
        f'state = pathlib.Path({str(state)!r})\n'
        'n = len(state.read_text().splitlines()) if state.exists() else 0\n'
        'state.open("a").write(json.dumps(sys.argv[1:]) + "\\n")\n'
        f'pathlib.Path({str(tmp_path)!r}, f"stdin{{n}}").write_text(sys.stdin.read())\n'
        f'print(json.dumps(json.load(open({str(answers)!r}))[n]))\n'
        f'sys.exit({rc})\n'
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script, state


def test_run_model_passes_no_tools_and_the_schema(tmp_path, monkeypatch):
    """The CLI gets no tools, the schema and the prompt on stdin; its structured output returns."""
    script, state = _fake_cli(
        tmp_path, [{'is_error': False, 'structured_output': {'entries': []}}]
    )
    monkeypatch.setenv('CLAUDE_BIN', str(script))
    assert draft.run_model('PROMPT', 'm') == {'entries': []}
    args = json.loads(state.read_text().splitlines()[0])
    assert args[args.index('--tools') + 1] == '' and args[args.index('--model') + 1] == 'm'
    assert json.loads(args[args.index('--json-schema') + 1])['required'] == ['entries']
    assert '-p' in args and not any(a == 'PROMPT' for a in args)
    assert (tmp_path / 'stdin0').read_text() == 'PROMPT'


@pytest.mark.parametrize(
    ('outputs', 'rc', 'message'),
    [
        ([{'is_error': True, 'structured_output': {'entries': []}}], 0, 'no structured output'),
        ([{'is_error': False, 'result': 'text'}], 0, 'no structured output'),
        ([{'is_error': False, 'structured_output': {'entries': []}}], 3, 'failed with code 3'),
    ],
)
def test_run_model_failures_stop_the_run(tmp_path, monkeypatch, outputs, rc, message):
    """An error result, a missing structured output or a failed call raises."""
    script, _ = _fake_cli(tmp_path, outputs, rc)
    monkeypatch.setenv('CLAUDE_BIN', str(script))
    with pytest.raises(common.DigestError, match=message):
        draft.run_model('p', 'm')


def test_draft_main_repairs_once_then_keeps_the_answer(tmp_path, monkeypatch):
    """A first answer that fails the checks gets one repair call with the failures; no third call."""
    bad = {'entries': [_entry(prs=['PROTEUS#9999'])]}
    good = {'entries': [_entry()]}
    script, state = _fake_cli(
        tmp_path, [{'structured_output': bad}, {'structured_output': good}, {}]
    )
    monkeypatch.setenv('CLAUDE_BIN', str(script))
    src, dst = tmp_path / 'c.json', tmp_path / 'd.json'
    src.write_text(json.dumps(_data()))
    assert draft.main([str(src), str(dst)]) == 0
    out = json.loads(dst.read_text())
    assert out['entries'] == good['entries'] and out['empty'] is False
    assert any('PROTEUS#9999' in f for f in out['first_failures'])
    assert len(state.read_text().splitlines()) == 2
    assert 'It failed these checks' in (tmp_path / 'stdin1').read_text()


def test_draft_main_skips_the_model_on_an_empty_window(tmp_path, monkeypatch):
    """A window with no merged PR and no release gives an empty draft without a model call."""
    monkeypatch.setenv('CLAUDE_BIN', str(tmp_path / 'missing'))
    src, dst = tmp_path / 'c.json', tmp_path / 'd.json'
    src.write_text(json.dumps(_data(prs=[_pr(status='open')], fact_list=[])))
    assert draft.main([str(src), str(dst)]) == 0
    assert json.loads(dst.read_text()) == {'entries': [], 'empty': True}


# post


@pytest.mark.parametrize(
    ('publish', 'event', 'post_input', 'backdated', 'live'),
    [
        (False, 'schedule', False, False, False),
        (True, 'schedule', False, False, True),
        (True, 'schedule', False, True, False),
        (True, 'workflow_dispatch', False, False, False),
        (True, 'workflow_dispatch', True, False, True),
        (True, 'workflow_dispatch', True, True, False),
        (False, 'workflow_dispatch', True, False, False),
        (True, 'push', False, False, False),
    ],
)
def test_decide(publish, event, post_input, backdated, live):
    """Only a switched-on, non-back-dated scheduled run or confirmed dispatch posts."""
    main = ('refs/heads/main', '1')
    assert post.decide({'publish': publish}, event, post_input, backdated, *main) is live


@pytest.mark.parametrize(
    ('ref', 'attempt'), [('refs/heads/tl/x', '1'), ('refs/heads/main', '2')]
)
def test_decide_takes_no_run_off_main_and_no_rerun_as_live(ref, attempt):
    """A ticked run off main or a rerun renders a dry-run body, as it deposits nothing."""
    assert post.decide({'publish': True}, 'schedule', True, False, 'refs/heads/main', '1')
    assert post.decide({'publish': True}, 'schedule', True, False, ref, attempt) is False


def test_decide_command_prints_the_output_line(tmp_path, capsys, monkeypatch):
    """The decide command reads the window and prints a line for GITHUB_OUTPUT."""
    src = tmp_path / 'c.json'
    data = _data()
    data['window']['backdated'] = False
    src.write_text(json.dumps(data))
    args = ['decide', str(src), '--event', 'schedule', '--post-input', 'false']
    monkeypatch.setenv('GITHUB_REF', 'refs/heads/main')
    monkeypatch.setenv('GITHUB_RUN_ATTEMPT', '1')
    monkeypatch.setattr(post, 'load_settings', lambda: {**_VALID, 'publish': False})
    assert post.main(args) == 0
    assert capsys.readouterr().out.strip() == 'live=false'
    monkeypatch.setattr(post, 'load_settings', lambda: {**_VALID, 'publish': True})
    post.main(args)
    assert capsys.readouterr().out.strip() == 'live=true'
    data['window']['backdated'] = True
    src.write_text(json.dumps(data))
    post.main(args)
    assert capsys.readouterr().out.strip() == 'live=false'
    data['window']['backdated'] = False
    src.write_text(json.dumps(data))
    for name, value in (('GITHUB_RUN_ATTEMPT', '2'), ('GITHUB_REF', 'refs/heads/x')):
        monkeypatch.setenv(name, value)
        post.main(args)
        assert capsys.readouterr().out.strip() == 'live=false', name


def _jobs():
    """The jobs of the workflow as text blocks, read without a YAML parser."""
    text = (_ROOT / '.github' / 'workflows' / 'weekly-digest.yml').read_text()
    parts = re.split(r'^  ([a-z]+):\n', text.split('\njobs:\n', 1)[1], flags=re.M)
    return text, dict(zip(parts[1::2], parts[2::2]))


def test_workflow_jobs_keep_the_model_token_away_from_write_tokens():
    """The draft job alone sees the model token and has no permissions; posting needs the live flag."""
    text, jobs = _jobs()
    assert set(jobs) == {'collect', 'draft', 'publish'}
    assert '\npermissions: {}\n' in text and 'shell: bash' in text
    assert '    permissions: {}\n' in jobs['draft']
    perms = re.search(r'    permissions:\n((?:      .*\n)+)', jobs['publish']).group(1)
    assert perms == '      contents: read\n      actions: read\n'
    perms = re.search(r'    permissions:\n((?:      .*\n)+)', jobs['collect']).group(1)
    assert perms == '      contents: read\n      discussions: read\n      actions: read\n'
    assert not re.search(r':\s*write\b', text)
    assert 'github.token' not in jobs['draft'] and 'GITHUB_TOKEN' not in jobs['draft']
    for name, job in jobs.items():
        assert ('CLAUDE_CODE_OAUTH_TOKEN' in job) is (name == 'draft'), name
    assert "if: steps.mode.outputs.live == 'true'" in jobs['publish']
    assert '@anthropic-ai/claude-code@2.1.318' in jobs['draft']


def test_workflow_uploads_the_evidence_of_a_failed_check():
    """The artifact with the check result is uploaded also when the check fails."""
    _, jobs = _jobs()
    upload = jobs['publish'][jobs['publish'].index('upload-artifact') :]
    assert 'if: always()' in upload.split('- name:')[0] and 'check.txt' in upload


def test_collect_joins_repositories_and_records_the_cut():
    """Collect reads each repository once and records how many bodies were kept."""
    settings_ = {
        **_VALID,
        'repos': ['FormingWorlds/JANUS', 'FormingWorlds/MORS'],
        'max_bodies': 1,
    }
    window = {'since': '2026-11-01T00:00:00Z', 'until': '2026-11-18T00:00:00Z'}
    mors = _janus()
    mors['repository']['pullRequests']['nodes'] = []
    mors['repository']['releases']['nodes'] = []
    out = collect.collect(_FakeGH([_janus(), mors]), settings_, window)
    assert [p['ref'] for p in out['prs']] == ['JANUS#105', 'JANUS#104', 'JANUS#103']
    assert (out['bodies_kept'], out['bodies_cut'], out['window']) == (1, 2, window)
    assert all('raw_body' not in p for p in out['prs'])


def test_collect_main_marks_a_dated_run_and_skips_the_state(tmp_path, monkeypatch):
    """With --since the previous post is not read and the window is back-dated."""
    seen = []
    monkeypatch.setattr(collect, 'GitHub', lambda: 'gh')
    monkeypatch.setattr(collect, 'window_state', lambda *a: seen.append(a))
    monkeypatch.setattr(
        collect, 'collect', lambda gh, s, w: {'window': w, 'prs': [], 'releases': []}
    )
    out = tmp_path / 'c.json'
    assert (
        collect.main(['--out', str(out), '--since', '2026-09-01', '--until', '2026-09-30']) == 0
    )
    window = json.loads(out.read_text())['window']
    assert window == {'since': SINCE, 'until': UNTIL, 'backdated': True}
    assert seen == []
    monkeypatch.setattr(collect, 'window_state', lambda *a: {'until': '2026-11-10T00:00:00Z'})
    assert collect.main(['--out', str(out), '--until', '2026-11-17']) == 0
    window = json.loads(out.read_text())['window']
    assert window['since'] == '2026-11-10T00:00:00Z' and 'previous' not in window


def test_known_keys_cover_every_tracked_file_kind():
    """Config paths, helpfile columns and default-file keys with _ or . are known keys."""
    gh = _FakeGH(
        files={
            ('a/P', facts.OUTPUT_SCHEMA, None): json.dumps(
                {'keys': [{'name': 'T_surf'}, {'name': 'Time'}]}
            ),
            ('a/Z', 'input/default.toml', None): '[eos]\nmushy = 1\n',
        }
    )
    keys = facts.known_keys(
        gh, {'tracked': {'a/P': [facts.OUTPUT_SCHEMA], 'a/Z': ['input/default.toml']}}, []
    )
    assert keys == {'T_surf', 'eos.mushy'}


def test_facts_main_rewrites_the_file(tmp_path, monkeypatch):
    """The command adds facts and known keys to the collected file in place."""
    path = tmp_path / 'c.json'
    path.write_text(json.dumps({'prs': []}))
    monkeypatch.setattr(facts, 'GitHub', lambda: _FakeGH())
    monkeypatch.setattr(facts, 'load_settings', lambda: {'tracked': {}})
    assert facts.main([str(path)]) == 0
    assert json.loads(path.read_text()) == {
        'prs': [],
        'facts': [],
        'facts_unreadable': [],
        'known_keys': [],
    }


# markdown and autolink forms that must not reach a post


@pytest.mark.parametrize(
    ('change', 'message'),
    [
        ({'text': '[x]: //evil.example/phish'}, 'text holds a markdown link'),
        ({'title': 'Grain size [details][x]'}, 'text holds a markdown link'),
        ({'text': 'See //evil.example/x for more.'}, 'text holds a URL'),
        ({'text': 'Write to mailto:x for more.'}, 'text holds a URL'),
        ({'text': 'This follows GH-12 and GH-13.'}, 'text holds a # reference'),
        ({'text': 'It reverts commit 1a2b3c4d5e6f.'}, 'text holds a commit id'),
        ({'text': 'Thanks &#x40;alice and &commat;bob.'}, 'text holds an HTML entity'),
        ({'text': 'Thanks ＠alice.'}, 'text holds an @'),
        (
            {'text': 'The grain size default is now -0.001 m.'},
            'number -0.001 is in no cited source',
        ),
        ({'text': 'Now 1,000,000 grains.'}, 'number 1,000,000 is in no cited source'),
        ({'text': 'Now 0.1⁻³ m.'}, 'text holds a superscript'),
        (
            {'text': 'The Interior_Energetics.RFRONT_LOC moved.'},
            'key interior_energetics.rfront_loc',
        ),
        ({'text': 'The energetics.rfront_loc moved.'}, 'key energetics.rfront_loc'),
        ({'section': 'bogus'}, 'unknown section bogus'),
    ],
)
def test_check_rejects_more_link_and_value_forms(change, message):
    """Reference links, autolinks, entities, look-alikes, signs, groups and partial keys fail."""
    fails = check.check(_data(), _draft(_entry(**change)))
    assert any(message in f for f in fails), fails


def test_check_rejects_a_string_value_of_a_cited_fact():
    """Text may not repeat the old string value of a cited change, so it cannot state the change backwards."""
    fact = _fact(key='interior_energetics.mixing_length', old='"nearest"', new='"constant"')
    data = _data(fact_list=[fact])
    data['known_keys'].append('interior_energetics.mixing_length')
    warned = check.warnings(
        data, _draft(_entry(text='The default mixing length is now nearest.'))
    )
    assert any('old value "nearest" of fact F1' in w for w in warned), warned
    assert (
        check.check(data, _draft(_entry(text='The default mixing length is now constant.')))
        == []
    )
    assert (
        check.check(data, _draft(_entry(text='The default mixing length rule changed.'))) == []
    )


@pytest.mark.parametrize(
    'field', ['section', 'title', 'text', 'prs', 'releases', 'facts', 'logins']
)
def test_check_reports_a_missing_or_mistyped_field(field):
    """A malformed entry is a failure, not a crash, so the repair round can run."""
    entry = _entry()
    del entry[field]
    assert any(f'field {field}' in f for f in check.check(_data(), _draft(entry)))
    bad = _entry(**{field: 5})
    assert any(f'field {field}' in f for f in check.check(_data(), _draft(bad)))


def test_render_makes_model_text_inert():
    """Markdown in model text is escaped, so it cannot form a link, a heading or a table cell."""
    entry = _entry(
        section='capabilities',
        facts=[],
        title='Lid [details][x] | cell',
        text='# Big <b>news</b> *now* [x]: /evil and `x`',
    )
    body, _ = _render(_draft(entry))
    line = next(x for x in body.splitlines() if x.startswith('### '))
    assert line == '### Lid \\[details\\]\\[x\\] / cell'
    assert '\\# Big \\<b\\>news\\</b\\> \\*now\\* \\[x\\]: /evil and \\`x\\`' in body


def test_fact_values_cannot_break_a_row_or_spoof_the_state():
    """A carriage return or a state marker in a fact value is neutralised."""
    assert render.value('3000.0\r| injected') == '`3000.0   injected`'
    spoof = render.value('<!-- weekly-digest-state {"until":"2099-01-01"} -->')
    assert '<!--' not in spoof and '-->' not in spoof
    assert render.value('a --!> b <!-- c') == '`a   b   c`'
    assert render.value('>=26.11.8') == '`>=26.11.8`' and render.value('<2') == '`<2`'


def test_state_marker_is_the_last_one_in_the_body():
    """Only the marker at the end of a post counts, so a marker in the content cannot steer the window."""
    body = 'x <!-- weekly-digest-state {"until":"2099-01-01T00:00:00Z"} --> y\n<!-- weekly-digest-state {"until":"2026-11-16T22:30:00Z"} -->\n'
    assert collect.parse_state(body) == {'until': '2026-11-16T22:30:00Z'}
    assert collect.parse_state('no marker') is None


def test_release_tag_cannot_form_a_link():
    """A release tag with brackets or a pipe is cleaned in the link text."""
    rel = dict(_release(), ref='AGNI@1.0](/x)|y')
    assert (
        render.links([rel])
        == '[AGNI 1.0\\]\\(/x\\)/y](https://github.com/nichollsh/AGNI/releases/tag/1.13.0)'
    )


def test_collect_drops_prs_merged_into_another_branch():
    """A pull request merged into a feature branch is not a merge of the repository."""
    page = _janus()
    for node in page['repository']['pullRequests']['nodes']:
        node['baseRefName'] = 'feature'
    page['repository']['defaultBranchRef'] = {'name': 'main'}
    window = {'since': '2026-11-01T00:00:00Z', 'until': '2026-11-18T00:00:00Z'}
    prs, _ = collect.collect_repo(_FakeGH([page]), 'FormingWorlds/JANUS', window)
    assert prs == []


def test_github_retries_a_network_error_and_rejects_a_missing_graphql_answer(monkeypatch):
    """A reset connection is retried; a GraphQL 404 is a digest error, not a TypeError."""
    import urllib.error

    calls = []

    def flaky(req, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise urllib.error.URLError('reset')
        return _Resp(b'ok')

    monkeypatch.setattr(common.OPENER, 'open', flaky)
    monkeypatch.setattr(common.time, 'sleep', lambda s: None)
    assert common.GitHub('t').raw_file('a/b', 'f', None) == 'ok'
    _urlopen_raises(monkeypatch, _http_error(404))
    with pytest.raises(common.DigestError, match='GraphQL'):
        common.GitHub('t').graphql('{x}')


def test_known_keys_fail_when_a_tracked_file_is_missing():
    """A schema that cannot be read stops the run instead of turning the key check off."""
    with pytest.raises(common.DigestError, match='cannot read'):
        facts.known_keys(_FakeGH(), {'tracked': {'a/P': [facts.CONFIG_SCHEMA]}}, [])


def test_model_runs_outside_the_repository(tmp_path, monkeypatch):
    """The CLI starts in an empty folder, so no project instruction file joins the prompt."""
    script, _ = _fake_cli(tmp_path, [{'structured_output': {'entries': []}}])
    log = tmp_path / 'cwd.txt'
    script.write_text(
        script.read_text().replace(
            'import json, sys, pathlib\n',
            f'import json, sys, pathlib, os\npathlib.Path({str(log)!r}).write_text(os.getcwd())\n',
        )
    )
    monkeypatch.setenv('CLAUDE_BIN', str(script))
    draft.run_model('p', 'm')
    cwd = Path(log.read_text())
    assert cwd != _ROOT and not (cwd / 'CLAUDE.md').exists() and _ROOT not in cwd.parents


def test_previous_state_skips_a_malformed_marker_of_a_person():
    """A broken marker in a post by anybody else neither crashes the run nor counts."""
    bad = _post(author='mallory', kind='User', state='{oops}')
    posts = {'repository': {'discussions': {'nodes': [bad, _post()]}}}
    state = collect.previous_state(
        _FakeGH([_CATS, posts]), 'FormingWorlds/PROTEUS', 'weekly-digest'
    )
    assert state['until'] == '2026-11-16T22:30:00Z'
    assert collect.parse_state('<!-- weekly-digest-state {oops} -->') is None
    assert collect.parse_state('<!-- weekly-digest-state ["x"] -->') is None


def test_check_rejects_a_numeric_value_stated_backwards():
    """The old number of a cited change is no source, so the text cannot state it as the new value."""
    data = _data()
    data['prs'][0]['body'] = 'Settling velocity scales with grain radius squared.'
    fails = check.check(data, _draft(_entry(text='The default grain size is now 0.1 m.')))
    assert any('number 0.1 is in no cited source' in f for f in fails), fails
    fails = check.check(data, _draft(_entry(text='The default grain size is now −0.001 m.')))
    assert any('number -0.001 is in no cited source' in f for f in fails), fails


def test_check_accepts_subscripts_and_rejects_uppercase_commit_ids():
    """Chemical formulas with subscripts pass; a commit id in capitals still fails."""
    assert check.check(_data(), _draft(_entry(text='Outgassed CO₂ changed.'))) == []
    fails = check.check(_data(), _draft(_entry(text='It reverts 1A2B3C4D5E6F.')))
    assert any('commit id' in f for f in fails), fails


def test_mutation_is_sent_once_on_a_network_error(monkeypatch):
    """A create call is not retried, so a lost answer cannot post the digest twice."""
    calls = []

    def flaky(req, timeout):
        calls.append(1)
        raise TimeoutError('read timeout')

    monkeypatch.setattr(common.OPENER, 'open', flaky)
    monkeypatch.setattr(common.time, 'sleep', lambda s: None)
    with pytest.raises(common.DigestError):
        common.GitHub('t').graphql('mutation {x}', retry=False)
    assert len(calls) == 1


def test_render_escapes_dollar_and_release_url():
    """A dollar sign cannot start math, and a release URL cannot close its link early."""
    assert render.escape('costs $5 and $6') == 'costs \\$5 and \\$6'
    rel = dict(_release(), url='https://github.com/a/b/releases/tag/1.0)|x y')
    assert render.links([rel]).endswith('(https://github.com/a/b/releases/tag/1.0%29%7Cx%20y)')


@pytest.mark.parametrize(
    ('text', 'message'),
    [
        ('Runs take 1\u200b000 steps.', 'an invisible character'),
        ('Also rfront\u200b_loc changed.', 'an invisible character'),
        ('Shown as \u202e1.0\u202c now.', 'an invisible character'),
        ('Half is ½ now.', 'a special number character'),
        ('Now ‐0.001 m.', 'number -0.001 is in no cited source'),
        ('Now ˗0.001 m.', 'number -0.001 is in no cited source'),
        ('Runs are x100 faster.', 'number 100 is in no cited source'),
        ('Grain size now r0.5 m.', 'number 0.5 is in no cited source'),
    ],
)
def test_check_rejects_hidden_characters_dashes_and_prefixed_numbers(text, message):
    """Invisible characters, fraction characters, dash-like signs and letter-prefixed numbers fail."""
    fails = check.check(_data(), _draft(_entry(text=text)))
    assert any(message in f for f in fails), fails


def test_number_signs_match_in_text_and_source():
    """A Unicode minus in a source matches an ASCII minus in the text, and formulas give no number."""
    assert check.numbers('−0.8 and H2O and CO₂') == {'-0.8'}
    data = _data()
    data['prs'][0]['body'] = 'The offset is now −0.8 dex.'
    assert check.check(data, _draft(_entry(text='The offset is now -0.8 dex.'))) == []


def test_quiet_week_note_is_a_paragraph():
    """The quiet-week sentence is a paragraph of its own, between the lede and the marker."""
    body, _ = _render(_draft(empty=True), _data(prs=[], fact_list=[]))
    assert (
        '\n\nQuiet week: ' in body
        and '2026-09-30T00:00:00Z).\n\n<!-- weekly-digest-state' in body
    )


def test_http_protocol_errors_are_handled(monkeypatch, capsys):
    """A broken HTTP answer from GitHub is a digest error."""
    import http.client

    _urlopen_raises(monkeypatch, http.client.IncompleteRead(b''))
    monkeypatch.setattr(common.time, 'sleep', lambda s: None)
    with pytest.raises(common.DigestError):
        common.GitHub('t').graphql('{x}')


@pytest.mark.parametrize('marker', ['{"until":1}', '{"x":1}', '{"until":"garbage"}', '{}'])
def test_state_without_a_valid_end_is_ignored(marker):
    """A marker whose window end is missing or not a time counts as no marker."""
    good = '<!-- weekly-digest-state {"until":"2026-11-16T22:30:00Z"} -->'
    assert collect.parse_state(f'{good}\n<!-- weekly-digest-state {marker} -->') is None
    assert collect.parse_state(f'<!-- weekly-digest-state {marker} -->\n{good}') == {
        'until': '2026-11-16T22:30:00Z'
    }


def test_previous_state_passes_over_a_broken_bot_marker():
    """A bot post with a broken marker is skipped and the next bot post gives the state."""
    posts = {'repository': {'discussions': {'nodes': [_post(state='{oops}'), _post()]}}}
    state = collect.previous_state(
        _FakeGH([_CATS, posts]), 'FormingWorlds/PROTEUS', 'weekly-digest'
    )
    assert state['until'] == '2026-11-16T22:30:00Z'


def test_check_survivor_cases():
    """Close cases: a subscript minus, a near number, a non-string list item, a value change, a 3-letter value."""
    fails = check.check(_data(), _draft(_entry(text='Now ₋0.001 m.')))
    assert any('number -0.001 is in no cited source' in f for f in fails), fails
    fails = check.check(_data(), _draft(_entry(text='The grain size is now 0.105 m.')))
    assert any('number 0.105 is in no cited source' in f for f in fails), fails
    assert any('field prs' in f for f in check.check(_data(), _draft(_entry(prs=[849]))))
    fact = {**_fact(key='planet.mode', old='"off"', new='"auto"'), 'change': 'value'}
    warned = check.warnings(
        _data(fact_list=[fact]), _draft(_entry(text='The mode is now off.'))
    )
    assert any('old value "off" of fact F1' in w for w in warned), warned


def test_previous_state_ignores_another_bot():
    """A marker in a post by a bot other than the workflow does not count."""
    other = _post(author='dependabot', state='{"until":"2020-01-01T00:00:00Z"}')
    posts = {'repository': {'discussions': {'nodes': [other, _post()]}}}
    state = collect.previous_state(
        _FakeGH([_CATS, posts]), 'FormingWorlds/PROTEUS', 'weekly-digest'
    )
    assert state['until'] == '2026-11-16T22:30:00Z'


def test_fact_line_falsy_default_value_change_and_cap_edge():
    """A falsy new default is printed, a value change reads like a default, and 4 lines need no count."""
    added = {**_fact(), 'change': 'added', 'old': None, 'new': 0}
    assert render.fact_line(added) == '`interior_energetics.grain_size` added, default `0`'
    assert (
        render.fact_line({**_fact(), 'change': 'value'})
        == '`interior_energetics.grain_size`: `0.1` → `0.001`'
    )
    four = [_fact(f'F{i}', key=f'k{i}') for i in range(render.MAX_FACTS)]
    assert 'more' not in render.facts_text(four) and render.facts_text(four).count(';') == 3


def test_render_follows_the_highlights_layout():
    """Sections, lede, note line and table follow the September highlights page."""
    data = _data(prs=[_pr(), _pr('PROTEUS#900', status='open', author='carol')])
    entries = [
        _entry(
            section='open',
            prs=['PROTEUS#900'],
            facts=[],
            logins=['carol'],
            title='O',
            text='Needs review.',
        ),
        _entry(section='design', facts=[], title='D'),
        _entry(section='install', facts=[], title='I', action=True, text='Update Julia.'),
        _entry(section='install', facts=[], title='J', action=False, text='Faster install.'),
        _entry(section='data', facts=[], title='E'),
        _entry(section='capabilities', facts=[], title='C'),
        _entry(),
    ]
    body, _ = _render(_draft(*entries), data)
    heads = [x for x in body.splitlines() if x.startswith('## ')]
    assert heads == [
        '## Changes that affect your results',
        '## New capabilities',
        '## Installing and running',
        '## Data and licensing',
        '## Design choices to look at',
        '## In review, coming soon',
    ]
    paragraphs = body.split('\n\n')
    lede = 'Additions and changes from across the ecosystem that affect more than one project. This is a selection, not a complete change list.'
    assert paragraphs[1].startswith('Collected between ')
    assert paragraphs[2] == lede and paragraphs[3].startswith(
        'This digest is written automatically'
    )
    assert (
        'Runs started after these merges will not reproduce earlier runs with the same config. Compare old and new runs with care, and check whether any figures in progress need a rerun.'
        in body
    )
    assert '| Setting | Change | Merged | Links |\n| --- | --- | --- | --- |' in body
    assert (
        body.count('Action for everyone') == 1
        and '**Action for everyone:** Update Julia.' in body
    )


@pytest.mark.parametrize(
    ('since', 'until', 'days'),
    [
        ('2026-09-01T00:00:00Z', '2026-09-30T00:00:00Z', '1 and 29 September 2026'),
        ('2026-09-24T07:00:00Z', '2026-10-06T07:00:00Z', '24 September and 6 October 2026'),
        ('2025-12-30T00:00:00Z', '2026-01-02T00:00:00Z', '30 December 2025 and 1 January 2026'),
        ('2026-10-06T00:00:00Z', '2026-10-06T00:00:00Z', '6 October 2026'),
        ('2026-10-06T07:00:00Z', '2026-10-06T09:00:00Z', '6 October 2026'),
    ],
)
def test_window_dates(since, until, days):
    """The footer names the first and last day of the window in the form of the highlights page."""
    assert (
        render.window_dates({'since': since, 'until': until})
        == f'{days} (UTC {since} to {until})'
    )


def test_quiet_week_uses_readable_dates():
    """The quiet-week line names the days like the footer."""
    body, _ = _render(_draft(empty=True), _data(prs=[], fact_list=[]))
    assert 'between 1 and 29 September 2026 (UTC' in body.split('---')[0]


def test_old_draft_without_action_renders():
    """A draft made before the action field passes the check and renders with no marker."""
    entry = _entry(section='install', facts=[])
    assert 'action' not in entry
    assert check.check(_data(), _draft(entry)) == []
    body, _ = _render(_draft(entry))
    assert 'Action for everyone' not in body


@pytest.mark.parametrize('value', [None, 1, 0, 'true', [True]])
def test_check_action_must_be_boolean(value):
    """A non-boolean action marker is a shape failure."""
    assert any('field action' in f for f in check.check(_data(), _draft(_entry(action=value))))


@pytest.mark.parametrize(
    ('change', 'message'),
    [
        ({'action': True}, 'action is only for section install'),
        (
            {
                'section': 'open',
                'prs': ['PROTEUS#900'],
                'facts': [],
                'logins': ['carol'],
                'action': True,
            },
            'action is only for section install',
        ),
        (
            {
                'section': 'install',
                'facts': [],
                'action': True,
                'text': 'Action for everyone: update Julia.',
            },
            'text holds the action marker',
        ),
        (
            {'section': 'capabilities', 'facts': [], 'text': 'Action for everyone: reinstall.'},
            'text holds the action marker',
        ),
    ],
)
def test_check_action_rules(change, message):
    """The marker comes only from the field, and the field only in Installing and running."""
    data = _data(prs=[_pr(), _pr('PROTEUS#900', status='open', author='carol')])
    fails = check.check(data, _draft(_entry(**change)))
    assert any(message in f for f in fails), fails
    assert check.check(data, _draft(_entry(section='install', facts=[], action=True))) == []
    assert check.check(data, _draft(_entry(action=False))) == []


# guards, dedupe and text rules


def test_check_output_is_inert_in_the_log_and_the_summary(tmp_path, capsys):
    """Model text in a failure line is one JSON string; the summary is an escaped pre block."""
    src, bad = tmp_path / 'c.json', tmp_path / 'd.json'
    src.write_text(json.dumps(_data()))
    title = '[w](https://evil.example) </pre><b>x</b> @egpbos'
    bad.write_text(json.dumps(_draft(_entry(title=title, logins=['x\n::warning::injected']))))
    out, summary = tmp_path / 'check.txt', tmp_path / 'summary.md'
    summary.write_text('before\n')
    assert check.main([str(src), str(bad), '--out', str(out), '--summary', str(summary)]) == 1
    printed = capsys.readouterr().out
    assert printed == out.read_text()
    lines = printed.splitlines()
    assert all(line.startswith('FAIL "') for line in lines[:-1]), lines
    assert not any(line.startswith('::') for line in lines)
    text = summary.read_text()
    assert text.startswith('before\n<pre>\n') and text.endswith('</pre>\n')
    assert text.count('<') == 2 and '&lt;/pre&gt;' in text


def test_model_error_text_is_one_json_string(tmp_path, monkeypatch):
    """The CLI error tail cannot start a workflow command line in the log."""
    script = tmp_path / 'claude'
    script.write_text(
        f'#!{sys.executable}\nimport sys\nsys.stderr.write("a\\n::warning::x")\nsys.exit(2)\n'
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv('CLAUDE_BIN', str(script))
    with pytest.raises(common.DigestError) as err:
        draft.run_model('p', 'm')
    assert '\n' not in str(err.value) and '"a\\n::warning::x"' in str(err.value)


def _publish(
    tmp_path,
    monkeypatch,
    last,
    until,
    run_id='9',
    entry=None,
    live=True,
    event='schedule',
    post_input='false',
    tamper=None,
    run_url='',
    prs=None,
    commits=False,
    ref='refs/heads/main',
    attempt='1',
    keep_output=False,
    unset=None,
    **window,
):
    """Render a digest for ``until`` and run deposit against a newest live digest ``last``.

    ``entry`` replaces the draft after the render, as a draft that failed the check.
    """
    data = _cdata(prs=prs) if commits else _data(prs=prs)
    data['window'].update({'until': until, 'backdated': False, **window})
    src, dft, out = tmp_path / 'c.json', tmp_path / 'd.json', tmp_path / 'out'
    src.write_text(json.dumps(data))
    dft.write_text(json.dumps(_draft(_centry() if commits else _entry())))
    render.main(
        [str(src), str(dft), str(out), '--run-id', run_id, '--run-url', run_url]
        + (['--live'] if live else [])
    )
    if entry:
        dft.write_text(json.dumps(_draft(entry)))
    if tamper:
        doc = json.loads((out / 'digest.json').read_text())
        (out / 'digest.json').write_text(
            json.dumps(dict(doc, body=doc['body'].replace(*tamper)))
        )
    live_dir, ghout = tmp_path / 'live', tmp_path / 'gh_output'
    if not keep_output:
        shutil.rmtree(live_dir, ignore_errors=True)
        ghout.unlink(missing_ok=True)
    monkeypatch.setattr(post, 'load_settings', lambda: {**_VALID, 'publish': True})
    monkeypatch.setattr(post, 'GitHub', lambda: 'gh')
    monkeypatch.setattr(post, 'live_state', lambda *a: last)
    monkeypatch.setenv('GITHUB_REF', ref)
    monkeypatch.setenv('GITHUB_RUN_ATTEMPT', attempt)
    if unset:
        monkeypatch.delenv(unset)
    args = ['--event', event, '--post-input', post_input, '--run-url', run_url]
    args += ['--live-dir', str(live_dir), '--output', str(ghout)]
    rc = post.main(['deposit', str(src), str(dft), str(out), *args])
    doc = live_dir / 'digest.json'
    return rc, [json.loads(doc.read_text())['title']] if doc.exists() else []


_MON = '2026-11-23T22:23:00Z'


def test_publish_refuses_a_failed_check_a_backdated_window_or_publish_off(
    tmp_path, monkeypatch
):
    """The post command repeats every guard, so a broken shell step cannot post."""
    cases = [
        ({'entry': _entry(logins=['nobody'])}, '1 check failures'),
        ({'backdated': True}, 'the window is back-dated'),
        ({'event': 'workflow_dispatch'}, 'not a live run'),
        ({'live': False}, 'the body is a dry run'),
    ]
    for kwargs, reason in cases:
        with pytest.raises(common.DigestError) as err:
            _publish(tmp_path, monkeypatch, None, _MON, **kwargs)
        assert str(err.value) == f'not deposited: {reason}', kwargs
    rc, posted = _publish(
        tmp_path, monkeypatch, None, _MON, event='workflow_dispatch', post_input='true'
    )
    assert rc == 0 and posted == ['PROTEUS weekly digest, 24 November 2026']
    monkeypatch.setattr(post, 'load_settings', lambda: {**_VALID, 'publish': False})
    args = ['--event', 'schedule', '--post-input', 'false']
    with pytest.raises(common.DigestError, match='^not deposited: posting is switched off$'):
        post.main(['deposit', *(str(tmp_path / f) for f in ('c.json', 'd.json', 'out')), *args])


def _last(until, run_id='8', title='PROTEUS weekly digest, 24 November 2026'):
    return {'run_id': run_id, 'until': until, 'title': title}


@pytest.mark.parametrize(
    ('case', 'last', 'until', 'run_id', 'posts'),
    [
        ('rerun', _last(_MON, '7', 'x'), '2026-12-02T09:00:00Z', '7', False),
        ('recovery', _last('2026-11-25T10:00:00Z'), '2026-11-30T22:23:00Z', '9', True),
        ('twice', _last('2026-11-25T10:00:00Z'), '2026-11-25T15:00:00Z', '10', False),
        ('monday', _last('2026-11-23T10:00:00Z'), _MON, '9', False),
        ('no run ids', _last(_MON, '', 'x'), '2026-11-30T22:23:00Z', '', True),
        ('same end only', _last(_MON, '8', 'x'), _MON, '9', False),
        (
            'stale rerun',
            _last('2026-11-30T22:23:00Z', '9', 'x'),
            '2026-11-25T10:00:00Z',
            '8',
            False,
        ),
    ],
)
def test_publish_dedupe_cases(tmp_path, monkeypatch, capsys, case, last, until, run_id, posts):
    """One post per meeting and per run; a skip says why in an annotation and exits 0."""
    rc, posted = _publish(tmp_path, monkeypatch, last, until, run_id)
    assert rc == 0 and bool(posted) is posts, case
    if not posts:
        assert '::notice' in capsys.readouterr().out


def test_publish_stops_on_an_unknown_command(tmp_path):
    """An unknown command stops."""
    (tmp_path / 'c.json').write_text(json.dumps(_data()))
    with pytest.raises(SystemExit):
        post.main(['alert', str(tmp_path / 'c.json')])


def test_monday_dispatch_window_continues_at_its_end():
    """After a skipped schedule run the next window starts at the end of the dispatch."""
    state = {'until': '2026-11-23T10:00:00Z'}
    now = datetime(2026, 11, 30, 22, 23, tzinfo=timezone.utc)
    assert collect.resolve_window(None, None, state, now)['since'] == state['until']


@pytest.mark.parametrize(
    ('until', 'day'),
    [
        ('2026-11-23T22:23:00Z', '24 November'),  # Monday 23:23 CET
        ('2026-06-29T22:23:00Z', '30 June'),  # Tuesday 00:23 CEST
        ('2026-11-25T09:00:00Z', '24 November'),  # Wednesday recovery
        ('2026-11-29T20:00:00Z', '24 November'),  # Sunday
        ('2026-11-30T10:00:00Z', '1 December'),  # Monday daytime
        ('2026-11-24T10:00:00Z', '24 November'),  # Tuesday
        ('2026-06-22T22:23:00Z', '23 June'),  # Monday 22:23 UTC in summer
    ],
)
def test_title_is_the_meeting_tuesday(until, day):
    """The title is the Tuesday on or before the day after the window end, in Amsterdam time."""
    assert render.tuesday_title(until) == f'PROTEUS weekly digest, {day} {until[:4]}'


def test_state_marker_holds_the_run_id(tmp_path):
    """The run id goes into the state marker, so a re-run finds its own post."""
    src, dft, out = tmp_path / 'c.json', tmp_path / 'd.json', tmp_path / 'out'
    src.write_text(json.dumps(_data()))
    dft.write_text(json.dumps(_draft(_entry())))
    render.main([str(src), str(dft), str(out), '--run-id', '42'])
    body = json.loads((out / 'digest.json').read_text())['body']
    assert collect.parse_state(body)['run_id'] == '42'


def test_workflow_wiring_of_the_guards():
    """The check step fails the job, the decide step reads the window, and post repeats the guards."""
    text, jobs = _jobs()
    assert 'continue-on-error' not in text
    assert '||' not in re.sub(r'\$\{\{.*?\}\}', '', jobs['publish'])
    assert 'needs: draft' in jobs['publish'] and 'needs: collect' in jobs['draft']
    assert (
        'run: python tools/digest/check.py collected.json draft.json --out check.txt '
        '--summary "$GITHUB_STEP_SUMMARY"\n' in jobs['publish']
    )
    assert (
        'post.py decide collected.json --event "$EVENT" --post-input "$POST"' in jobs['publish']
    )
    assert '--run-id "$GITHUB_RUN_ID"' in jobs['publish']


@pytest.mark.parametrize(
    ('text', 'found'),
    [
        ('Runs are X100 faster.', {'100'}),
        ('Use V9.5 now.', {'9.5'}),
        ('Runs use mode_42 cells.', {'42'}),
        ('Water as H2O and CO2, and MgSiO3.', set()),
        ('Escape of H2O.', set()),
        ('v1.0.0 and x100', {'1.0.0', '100'}),
        ('Use V100 now.', {'100'}),
        ('The grid has N128 levels.', {'128'}),
        ('Uses S8 and H2.', {'8', '2'}),
        ('Water as H2O, CO2 and Fe2O3.', set()),
        ('Run No.5 is faster.', {'5'}),
        ('See Fig.3 and Sec.4.2.', {'3', '4.2'}),
        ('The surface warms by \u039450 K.', {'50'}),
        ('Now \u00e9100 m.', {'100'}),
        ('Now \u00b5100 m.', {'100'}),
        ('Now \u03940.5 K.', {'0.5'}),
    ],
)
def test_numbers_split_a_letter_or_underscore_prefix_but_keep_formulas(text, found):
    """Digits after one letter, a letter and a dot, or an underscore are a number; a formula is not."""
    assert check.numbers(text) == found


def test_truncated_file_list_diffs_every_tracked_file():
    """A pull request with more files than the query returns has every tracked file compared."""
    node = _node(merged='2026-09-05T00:00:00Z')
    node['files'] = {
        'totalCount': 250,
        'nodes': [{'path': 'src/a.py', 'changeType': 'MODIFIED'}],
    }
    record = collect.pr_record('FormingWorlds/PROTEUS', node, SINCE, UNTIL)
    assert record['files_truncated'] is True
    old, new = _schema(a={'default': 1}), _schema(a={'default': 2})
    files = {
        ('FormingWorlds/PROTEUS', facts.CONFIG_SCHEMA, 'p1'): old,
        ('FormingWorlds/PROTEUS', facts.CONFIG_SCHEMA, 'm1'): new,
        ('FormingWorlds/PROTEUS', facts.CONFIG_SCHEMA, None): new,
    }
    data = {'prs': [_pr(files=['src/a.py'], files_truncated=True)]}
    settings_ = {'tracked': {'FormingWorlds/PROTEUS': [facts.CONFIG_SCHEMA]}}
    facts.attach_facts(_FakeGH(files=files), data, settings_)
    assert [f['key'] for f in data['facts']] == ['a']


def test_previous_state_pages_until_a_bot_post():
    """Posts by people on the first page do not hide the newest bot post on a later page."""
    people = [_post(author='p', kind='User') for _ in range(3)]
    first = {
        'repository': {
            'discussions': {
                'nodes': people,
                'pageInfo': {'hasNextPage': True, 'endCursor': 'c1'},
            }
        }
    }
    second = {
        'repository': {
            'discussions': {
                'nodes': [_post()],
                'pageInfo': {'hasNextPage': False, 'endCursor': None},
            }
        }
    }
    gh = _FakeGH([_CATS, first, second])
    state = collect.previous_state(gh, 'FormingWorlds/PROTEUS', 'weekly-digest')
    assert state is not None, 'the bot post on page 2 was not found'
    assert state['until'] == '2026-11-16T22:30:00Z' and gh.queries[2]['cursor'] == 'c1'


def test_check_enforces_the_schema_lengths():
    """A title or text longer than the schema allows fails the check."""
    fails = check.check(_data(), _draft(_entry(title='a' * 81, text='b ' * 201)))
    assert any('title is longer than 80' in f for f in fails), fails
    assert any('text is longer than 400' in f for f in fails), fails


def test_render_refuses_a_body_over_the_post_limit(tmp_path, monkeypatch):
    """A body longer than a discussion can hold stops the run before the post step."""
    monkeypatch.setattr(render, 'BODY_LIMIT', 100)
    src, dft = tmp_path / 'c.json', tmp_path / 'd.json'
    src.write_text(json.dumps(_data()))
    dft.write_text(json.dumps(_draft(_entry())))
    with pytest.raises(common.DigestError, match='longer than'):
        render.main([str(src), str(dft), str(tmp_path / 'out')])


def test_summary_without_a_cut_says_every_body_was_read():
    """With no pull request cut, the summary does not count the titles of 0 others."""
    body, _ = _render(_draft(_entry()))
    assert 'the other 0' not in body and 'read the text of every pull request' in body


def test_open_prs_of_outside_accounts_are_dropped_and_logged():
    """An open pull request counts only from an owner, member, collaborator or contributor."""
    page = _janus()
    for node in page['repository']['pullRequests']['nodes']:
        if node['number'] in (105, 103):
            node['authorAssociation'] = 'NONE'
    settings_ = {**_VALID, 'repos': ['FormingWorlds/JANUS']}
    window = {'since': '2026-11-01T00:00:00Z', 'until': '2026-11-18T00:00:00Z'}
    out = collect.collect(_FakeGH([page]), settings_, window)
    assert [p['ref'] for p in out['prs']] == ['JANUS#104', 'JANUS#103']
    assert out['dropped_open'] == [
        {'ref': 'JANUS#105', 'login': 'stuitje', 'association': 'NONE'}
    ]


def test_collect_main_logs_the_dropped_open_prs(tmp_path, monkeypatch, capsys):
    """Each dropped pull request is printed and added to the summary as plain text."""
    dropped = [{'ref': 'JANUS#105', 'login': 'stuitje', 'association': 'NONE'}]
    monkeypatch.setattr(collect, 'GitHub', lambda: 'gh')
    monkeypatch.setattr(
        collect,
        'collect',
        lambda gh, s, w: {'window': w, 'prs': [], 'releases': [], 'dropped_open': dropped},
    )
    out, summary = tmp_path / 'c.json', tmp_path / 's.md'
    args = ['--out', str(out), '--since', '2026-09-01', '--until', '2026-09-30']
    assert collect.main([*args, '--summary', str(summary)]) == 0
    line = 'Open pull request left out: JANUS#105 by stuitje (association NONE)'
    assert line in capsys.readouterr().out
    assert summary.read_text() == f'<pre>\n{line}\n</pre>\n'


def test_workflow_collect_writes_the_summary():
    """The collect step adds the dropped pull requests to the run summary."""
    _, jobs = _jobs()
    assert '--summary "$GITHUB_STEP_SUMMARY"' in jobs['collect']


@pytest.mark.parametrize(
    ('association', 'kept'),
    [
        ('OWNER', True),
        ('MEMBER', True),
        ('COLLABORATOR', True),
        ('CONTRIBUTOR', True),
        ('NONE', False),
        ('FIRST_TIME_CONTRIBUTOR', False),
        ('FIRST_TIMER', False),
        ('MANNEQUIN', False),
    ],
)
def test_association_filter_for_each_value(association, kept):
    """Each author association GitHub reports is kept or left out as the rule says."""
    page = _janus()
    for node in page['repository']['pullRequests']['nodes']:
        node['authorAssociation'] = association
    settings_ = {**_VALID, 'repos': ['FormingWorlds/JANUS']}
    window = {'since': '2026-11-01T00:00:00Z', 'until': '2026-11-18T00:00:00Z'}
    out = collect.collect(_FakeGH([page]), settings_, window)
    assert ('JANUS#105' in [p['ref'] for p in out['prs']]) is kept


def test_model_stdout_tail_is_one_json_string(tmp_path, monkeypatch):
    """An error result of the CLI cannot start a workflow command line in the log."""
    script, _ = _fake_cli(tmp_path, [{'is_error': True, 'result': 'x\n::warning::y'}])
    monkeypatch.setenv('CLAUDE_BIN', str(script))
    with pytest.raises(common.DigestError) as err:
        draft.run_model('p', 'm')
    assert '\n' not in str(err.value) and '::warning::y' in str(err.value)


def test_limits_and_query_details():
    """Boundaries of the file list, the lengths and the body, the post cursor and the schedule."""
    node = _node(merged='2026-09-05T00:00:00Z')
    node['files'] = {'totalCount': 1, 'nodes': [{'path': 'a.py', 'changeType': 'MODIFIED'}]}
    assert (
        collect.pr_record('FormingWorlds/PROTEUS', node, SINCE, UNTIL)['files_truncated']
        is False
    )
    assert (
        check.check(_data(), _draft(_entry(title='a' * 80, text='The grain size is smaller.')))
        == []
    )
    text = ('Smaller grains settle slower. ' * 14)[:400]
    assert len(text) == 400 and check.check(_data(), _draft(_entry(text=text))) == []
    assert render.BODY_LIMIT == 65536
    assert 'after: $cursor' in collect.POSTS_QUERY
    text, _ = _jobs()
    triggers = text.split('\non:\n', 1)[1].split('\n\n', 1)[0]
    assert 'workflow_dispatch:' in triggers and 'schedule' not in triggers
    assert 'cancel-in-progress: false' in text


def test_collect_main_prints_no_empty_line(tmp_path, monkeypatch, capsys):
    """Without a dropped pull request the collect log is one line."""
    monkeypatch.setattr(collect, 'GitHub', lambda: 'gh')
    monkeypatch.setattr(
        collect, 'collect', lambda gh, s, w: {'window': w, 'prs': [], 'releases': []}
    )
    out = tmp_path / 'c.json'
    collect.main(['--out', str(out), '--since', '2026-09-01', '--until', '2026-09-30'])
    assert len(capsys.readouterr().out.splitlines()) == 1


def test_numbers_after_a_dot_and_letter_numbers():
    """A number written with a leading dot is a number; a Roman numeral character fails the text."""
    assert check.numbers('The step is .5 s.') == {'.5'}
    assert check.number_in('.5', {'0.5'})
    fails = check.check(_data(), _draft(_entry(text='Runs take about \u216b steps.')))
    assert any('special number character' in f for f in fails), fails


def test_body_limit_boundary(tmp_path, monkeypatch):
    """A body of exactly the limit passes; one character more stops the run."""
    src, dft = tmp_path / 'c.json', tmp_path / 'd.json'
    src.write_text(json.dumps(_data()))
    dft.write_text(json.dumps(_draft(_entry())))
    body, _ = render.render_body(_data(), _draft(_entry()), False, '', [])
    monkeypatch.setattr(render, 'BODY_LIMIT', len(body))
    try:
        assert render.main([str(src), str(dft), str(tmp_path / 'out')]) == 0
    except common.DigestError as err:
        pytest.fail(f'a body of exactly the limit was refused: {err}')
    monkeypatch.setattr(render, 'BODY_LIMIT', len(body) - 1)
    with pytest.raises(common.DigestError):
        render.main([str(src), str(dft), str(tmp_path / 'out')])


def test_post_step_alone_carries_the_live_inputs():
    """The env lines and arguments that deposit needs sit in the deposit step itself."""
    _, jobs = _jobs()
    step = jobs['publish'].split('- name: Deposit the live digest\n', 1)[1].split('      - ')[0]
    assert (
        'EVENT: ${{ github.event_name }}' in step
        and 'POST: ${{ inputs.post || false }}' in step
        and 'RUN_URL: ${{ github.server_url }}' in step
    )
    assert (
        'post.py deposit collected.json draft.json out --event "$EVENT" --post-input "$POST"'
        ' --run-url "$RUN_URL"' in step
    )


_SENTENCES = json.loads((_DATA / 'value_sentences.json').read_text())


@pytest.mark.parametrize('row', _SENTENCES, ids=[r['text'][:50] for r in _SENTENCES])
def test_value_sentence_corpus(row):
    """The old-value rule warns on every assignment of the old value and on no correct sentence."""
    fact = _fact(key=row['key'], old=row['old'], new=row['new'])
    warned = check.value_warnings('e', [row['text']], [fact])
    assert bool(warned) is row['warn'], warned


def test_value_warning_does_not_fail_the_check():
    """A sentence that states the old value warns; the check still passes and the post goes out."""
    draft_doc = _draft(_entry(title='Grain size', text='Grain size is set to 0.1 m.'))
    assert check.check(_data(), draft_doc) == []
    assert check.warnings(_data(), draft_doc) == [
        'entry "Grain size": text gives the old value "0.1" of fact F1 as the current value'
    ]
    entry = _entry(title='Slower settling by default', text='Settling is slower with 0.1 m.')
    assert check.warnings(_data(), _draft(entry)) == []
    added = {**_fact(), 'change': 'added'}
    assert check.value_warnings('e', ['Grain size is set to 0.1 m.'], [added]) == []


def test_check_main_prints_warnings_and_passes(tmp_path, capsys):
    """A warning is a WARN line, a warning annotation and a summary line; the exit code stays 0."""
    src, dft = tmp_path / 'c.json', tmp_path / 'd.json'
    src.write_text(json.dumps(_data()))
    dft.write_text(
        json.dumps(_draft(_entry(title='Grain size', text='Grain size is set to 0.1 m.')))
    )
    summary = tmp_path / 's.md'
    assert check.main([str(src), str(dft), '--summary', str(summary)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith('WARN "entry') and lines[1].startswith('::warning::"entry')
    assert lines[-1] == '0 failures and 1 warning in 1 entry'
    assert 'WARN &quot;entry' in summary.read_text()


def test_check_main_with_a_malformed_entry(tmp_path, capsys):
    """An entry with a missing field fails the check with a FAIL line and no traceback."""
    src, dft = tmp_path / 'c.json', tmp_path / 'd.json'
    src.write_text(json.dumps(_data()))
    entry = _entry()
    del entry['facts']
    dft.write_text(json.dumps(_draft(entry)))
    assert check.main([str(src), str(dft)]) == 1
    assert (
        'FAIL "entry \\"Smaller default grain size\\": field facts' in capsys.readouterr().out
    )


def test_warning_annotation_escapes_percent(tmp_path, capsys):
    """A percent sign in a warning cannot turn into a line break in the annotation."""
    src, dft = tmp_path / 'c.json', tmp_path / 'd.json'
    src.write_text(json.dumps(_data()))
    entry = _entry(title='Grain size %0A::error::x', text='Grain size is set to 0.1 m.')
    dft.write_text(json.dumps(_draft(entry)))
    check.main([str(src), str(dft)])
    note = [
        line for line in capsys.readouterr().out.splitlines() if line.startswith('::warning::')
    ]
    assert len(note) == 1 and '%250A' in note[0] and '%0A' not in note[0].replace('%250A', '')


def test_publish_notice_names_each_reason(tmp_path, monkeypatch, capsys):
    """The skip notice names the run id, the title or the window end that matched."""
    _publish(
        tmp_path,
        monkeypatch,
        _last('2026-11-30T22:23:00Z', '9', 'x'),
        '2026-11-25T10:00:00Z',
        '8',
    )
    assert 'has a window end that is not earlier' in capsys.readouterr().out
    _publish(tmp_path, monkeypatch, _last('2026-11-20T10:00:00Z', '9', 'x'), _MON, '9')
    assert 'has the same run id' in capsys.readouterr().out


# Rendered body, Unicode numbers, unreadable files, redirects, real-window fixtures

_GOOD = 'https://github.com/FormingWorlds/PROTEUS/pull/849'


@pytest.mark.parametrize(
    'text',
    [
        'See https:|/evil.example/login.',
        'See http:|/x.',
        'See ftp:|/x.',
        'See www.|x.',
        'Runs a||b.',
    ],
)
def test_check_reads_the_text_as_rendered(text):
    """A pipe that the render turns into a slash cannot hide a URL from the check."""
    fails = check.check(_data(), _draft(_entry(text=text)))
    assert any('a URL' in f for f in fails), fails


@pytest.mark.parametrize(
    ('bad', 'reason'),
    [
        ('See https://evil.example/x.', 'a URL'),
        ('See https\\://evil.example.', 'a URL'),
        ('See www.evil.example now.', 'a URL'),
        ('See www\\.evil.example now.', 'a URL'),
        ('See [x](https://evil.example).', 'a link to https://evil.example'),
        ('See <a href="x">.', 'HTML'),
        ('Ask @mallory.', 'a mention of mallory'),
        ('Mail bob@evil.example.', 'an @'),
        ('See PROTEUS #12 and #12.', 'a # reference'),
        ('See PROTEUS\\#12.', 'a # reference'),
        ('See GH-12.', 'a # reference'),
        ('Use &#64; here.', 'an HTML entity'),
        ('\n[y]: /evil\n', 'a bracket'),
        ('The old run was defaced.', 'a commit id'),
        ('See run 1234567.', 'a commit id'),
        ('By cafe123 now.', 'a commit id'),
    ],
)
def test_scan_body_allows_only_collected_links_and_authors(bad, reason):
    """The rendered body links only to collected items and the run, and mentions nobody."""
    body, _ = _render(_draft(_entry()), live=True)
    allowed = (render.allowed_urls(_data(), 'https://run', []), [])
    assert (
        '[alice](https://github.com/alice)' in body and render.scan_body(body, *allowed) == []
    )
    assert reason in render.scan_body(body.replace('The default grain size', bad, 1), *allowed)


def test_publish_refuses_a_body_with_a_foreign_link(tmp_path, monkeypatch):
    """Publish scans the final body, so a link that the check missed is never posted."""
    with pytest.raises(common.DigestError, match=r'^not deposited: \d+ link problems$'):
        _publish(
            tmp_path,
            monkeypatch,
            None,
            _MON,
            tamper=('The default', 'See https://e.x. The default'),
        )


_WORDS = ['https', 'http', 'ftp', 'www', 'alice', 'GH-', '<!--', '-->', 'mailto']
_TOKENS = st.sampled_from([*_WORDS, *':|/.@#1<a[]()`\\-\u2013!&;_*x '])


_FRAGMENTS = st.lists(
    st.tuples(
        st.sampled_from(
            ['https:', 'http:', 'ftp:', 'www.', 'mailto:', '/', 'x', 'e.example', '\\']
        ),
        st.sampled_from(['', ' ', '|', '\u2013']),
    ),
    max_size=6,
).map(lambda pairs: ''.join(w + s for w, s in pairs))


@settings(max_examples=1000, deadline=None, derandomize=True)
@given(
    st.one_of(_FRAGMENTS, st.lists(_TOKENS, max_size=12).map(''.join)),
    st.lists(_TOKENS, max_size=8).map(''.join),
)
def test_checked_text_renders_without_foreign_links(text, value):
    """For any model text and fact value, either the check fails or the body passes the scan."""
    data = _data(fact_list=[_fact(new=value)])
    dft = _draft(_entry(text=text or 'x'))
    if check.check(data, dft):
        return
    body, _ = render.render_body(data, dft, True, 'https://run', [])
    assert render.scan_body(body, render.allowed_urls(data, 'https://run', []), []) == []


def test_workflow_dry_runs_cannot_cancel_a_live_run():
    """Only live runs share a concurrency group; each dry run has its own."""
    text, _ = _jobs()
    assert (
        "group: weekly-digest-${{ (inputs.post && !inputs.since && !inputs.until) && 'live' "
        '|| github.run_id }}' in text
    )


def test_empty_and_missing_fact_values_render_as_words():
    """An empty value or a missing one is a word, not an empty code span."""
    assert (
        render.value('') == render.value('  ') == '(empty)' and render.value(None) == '(none)'
    )
    line = render.fact_line(_fact(old='', new=None))
    assert line == '`interior_energetics.grain_size`: (empty) \u2192 (none)'
    assert render.value('|') == render.value('`') == '(not shown)'
    added = _fact(key='dependencies:scipy', old=None, new='')
    assert render.fact_line(dict(added, change='added')) == '`dependencies:scipy` added'


def test_token_is_dropped_on_a_redirect_to_another_host():
    """A redirect keeps the token on the same host and drops it on another host."""
    handler = common.SameHostAuth()
    req = common.urllib.request.Request(
        'https://api.github.com/repos/a/b', headers={'Authorization': 'Bearer S'}
    )
    other = handler.redirect_request(req, None, 302, 'Found', {}, 'https://evil.example/y')
    same = handler.redirect_request(req, None, 302, 'Found', {}, 'https://api.github.com/r/1')
    assert not other.has_header('Authorization')
    assert same.get_header('Authorization') == 'Bearer S'
    down = handler.redirect_request(req, None, 302, 'Found', {}, 'http://api.github.com/r/1')
    assert not down.has_header('Authorization')
    assert any(isinstance(h, common.SameHostAuth) for h in common.OPENER.handlers)


@pytest.mark.parametrize(
    ('path', 'old', 'new', 'error'),
    [
        ('Project.toml', '[compat]\nJulia = "1"\n', '[compat\nbroken', 'TOMLDecodeError'),
        (facts.CONFIG_SCHEMA, _schema(a={}), '{broken', 'JSONDecodeError'),
        (
            facts.CONFIG_SCHEMA,
            _schema(a={}),
            json.dumps({'fields': [{'default': 1}]}),
            'KeyError',
        ),
        (
            'pyproject.toml',
            '[project]\ndependencies = ["a>=1"]\n',
            '[project]\ndependencies = [1]\n',
            'TypeError',
        ),
    ],
)
def test_an_unreadable_file_skips_only_its_facts(path, old, new, error):
    """A file that does not parse is recorded and skipped; other pull requests keep their facts."""
    repo = 'FormingWorlds/PROTEUS'
    bad = _pr('PROTEUS#1', files=[path], merge_oid='m', parent_oid='p')
    good = _pr('PROTEUS#2', files=['pyproject.toml'], merge_oid='m2', parent_oid='p2')
    files = {
        (repo, path, 'p'): old,
        (repo, path, 'm'): new,
        (repo, 'pyproject.toml', 'p2'): '[project]\ndependencies = ["a>=1"]\n',
        (repo, 'pyproject.toml', 'm2'): '[project]\ndependencies = ["a>=2"]\n',
        (repo, facts.CONFIG_SCHEMA, None): _schema(a={}),
    }
    data = {'prs': [bad, good]}
    try:
        facts.attach_facts(
            _FakeGH(files=files), data, {'tracked': {repo: [facts.CONFIG_SCHEMA]}}
        )
    except Exception as err:
        pytest.fail(f'an unreadable file stopped the run: {err!r}')
    assert [f['pr'] for f in data['facts']] == ['PROTEUS#2']
    (row,) = data['facts_unreadable']
    assert row['pr'] == 'PROTEUS#1' and row['file'] == path and row['error'].startswith(error)


def test_facts_main_writes_unreadable_files_to_the_summary(tmp_path, monkeypatch, capsys):
    """An unreadable file is named in the log and, escaped, in the job summary."""
    src, summary = tmp_path / 'c.json', tmp_path / 's.md'
    src.write_text(json.dumps({'prs': [_pr('PROTEUS#1', files=['Project.toml'])]}))
    files = {('FormingWorlds/PROTEUS', 'Project.toml', 'm1'): '[compat\n<b>'}
    monkeypatch.setattr(facts, 'GitHub', lambda: _FakeGH(files=files))
    monkeypatch.setattr(facts, 'load_settings', lambda: {'tracked': {}})
    assert facts.main([str(src), '--summary', str(summary)]) == 0
    assert 'PROTEUS#1 Project.toml' in capsys.readouterr().out
    text = summary.read_text()
    assert text.startswith('<pre>') and 'PROTEUS#1 Project.toml' in text and '<b>' not in text
    assert json.loads(src.read_text())['facts_unreadable'][0]['pr'] == 'PROTEUS#1'


def test_toml_dates_and_long_arrays_become_short_json_values():
    """A TOML date becomes text and a long array is cut, so the facts file is valid JSON."""
    out = facts.diff_file(
        'input/default.toml',
        'a = 2026-01-01\nb = [1]\nc = [2026-01-01]\n',
        f'a = 2026-01-02\nb = {list(range(10000))}\nc = [2026-01-02]\n',
    )
    json.dumps(out)
    by = {f['key']: f for f in out}
    assert by['a']['old'] == '2026-01-01' and by['a']['new'] == '2026-01-02'
    assert by['c']['new'] == ['2026-01-02'] and by['b']['old'] == [1]
    assert isinstance(by['b']['new'], str) and by['b']['new'].endswith(' [cut]')
    assert len(by['b']['new']) == facts.DESCRIPTION_CHARS + len(' [cut]')


@pytest.mark.parametrize('name', ['sep', 'nov03', 'nov10'])
def test_real_windows_pass_the_check_and_the_link_scan(name):
    """Drafts of 3 real windows, cut to their cited items, give no failure and no warning."""
    blob = json.loads((_DATA / f'window_{name}.json').read_text())
    data, dft = blob['collected'], blob['draft']
    assert check.check(data, dft) == [] and check.warnings(data, dft) == []
    body, _ = render.render_body(data, dft, True, 'https://run', _VALID['bots'])
    urls = render.allowed_urls(data, 'https://run', _VALID['bots'])
    assert render.scan_body(body, urls, []) == []


def test_workflow_overwrites_artifacts_and_reports_unreadable_files():
    """Each upload overwrites an artifact of a re-run, and facts.py writes the summary."""
    text, jobs = _jobs()
    assert text.count('actions/upload-artifact@v6') == text.count('overwrite: true') == 4
    assert (
        'python tools/digest/facts.py collected.json --summary "$GITHUB_STEP_SUMMARY"'
        in jobs['collect']
    )


def test_logins_shaped_like_references_are_profile_links():
    """A login shaped like a reference or commit id is link text, and a bot a code span, so neither forms a link of its own."""
    prs = [
        _pr('PROTEUS#849', author='GH-12'),
        _pr('PROTEUS#850', author='GH-12'),
        _pr('PROTEUS#851', author='cafe123'),
        _pr('PROTEUS#852', author='cafe123'),
        _pr('PROTEUS#853', author='renovate[bot]', kind='Bot'),
    ]
    entries = [
        _entry(section='install', facts=[], prs=[p['ref']], title=f'T{"abcde"[i]}', logins=[])
        for i, p in enumerate(prs)
    ]
    data = _data(prs=prs, fact_list=[])
    assert check.check(data, _draft(*entries)) == []
    body, _ = _render(_draft(*entries), data, live=True, bots=())
    assert body.count('by [GH-12](https://github.com/GH-12)') == 2
    assert body.count('by [cafe123](https://github.com/cafe123)') == 2
    assert 'by `renovate[bot]`' in body and '@' not in body
    assert render.scan_body(body, render.allowed_urls(data, 'https://run', []), []) == []


@pytest.mark.parametrize('text', ['The old run was defaced.', 'See run 1234567.'])
def test_check_refuses_text_shaped_like_a_commit_id(text):
    """An all-letter or all-digit hex word of 7 or more characters fails the check."""
    fails = check.check(_data(), _draft(_entry(text=text)))
    assert any('a commit id' in f for f in fails), fails


class _UndecodableGH(_FakeGH):
    """Raises the error of a file whose bytes are not UTF-8."""

    def raw_file(self, repo, path, ref):
        if ref == 'm':
            raise UnicodeDecodeError('utf-8', b'\xff', 0, 1, 'invalid start byte')
        return super().raw_file(repo, path, ref)


def test_unreadable_files_at_any_point_do_not_stop_the_run():
    """Non-UTF-8 bytes, deep nesting and a file broken on the default branch are recorded and skipped."""
    repo = 'FormingWorlds/PROTEUS'
    files = {
        (repo, 'Project.toml', 'p'): '[compat]\nJulia = "1"\n',
        (repo, 'Project.toml', 'p2'): '[compat]\nJulia = "1"\n',
        (repo, 'Project.toml', 'm2'): 'x = ' + '[' * 100000,
        (repo, facts.CONFIG_SCHEMA, None): '{broken',
    }
    prs = [
        _pr('PROTEUS#1', files=['Project.toml'], merge_oid='m', parent_oid='p'),
        _pr('PROTEUS#2', files=['Project.toml'], merge_oid='m2', parent_oid='p2'),
    ]
    data = {'prs': prs}
    tracked = {'tracked': {repo: [facts.CONFIG_SCHEMA]}}
    try:
        facts.attach_facts(_UndecodableGH(files=files), data, tracked)
    except Exception as err:
        pytest.fail(f'an unreadable file stopped the run: {err!r}')
    rows = [(r['pr'], r['file'], r['error'].split(':')[0]) for r in data['facts_unreadable']]
    assert rows == [
        ('PROTEUS#1', 'Project.toml', 'UnicodeDecodeError'),
        ('PROTEUS#2', 'Project.toml', 'RecursionError'),
        (f'{repo} default branch', facts.CONFIG_SCHEMA, 'JSONDecodeError'),
    ]
    assert data['facts'] == [] and data['known_keys'] == []


class _BrokenTransportGH(_FakeGH):
    """Raises the error of an HTTP failure on the merge commit."""

    def raw_file(self, repo, path, ref):
        if ref == 'm':
            raise common.DigestError('GitHub request failed: HTTP 502')
        return super().raw_file(repo, path, ref)


def test_a_transport_error_stops_the_run_instead_of_a_skip():
    """An HTTP failure while a file is read propagates; it is never recorded as an unreadable file."""
    repo = 'FormingWorlds/PROTEUS'
    data = {'prs': [_pr('PROTEUS#1', files=['pyproject.toml'], merge_oid='m', parent_oid='p')]}
    files = {(repo, 'pyproject.toml', 'p'): '[project]\ndependencies = ["a>=1"]\n'}
    with pytest.raises(common.DigestError, match='HTTP 502'):
        facts.attach_facts(_BrokenTransportGH(files=files), data, {'tracked': {}})
    assert 'facts_unreadable' not in data


def test_unchanged_nan_gives_no_fact():
    """A nan value that does not change is not a change."""
    text = 'a = nan\nb = [nan]\n'
    assert facts.diff_file('input/default.toml', text, text) == []


def test_publish_allows_the_link_to_its_own_run(tmp_path, monkeypatch):
    """The footer link to the run passes the scan only because publish gets the run URL."""
    url = 'https://github.com/FormingWorlds/PROTEUS/actions/runs/9'
    try:
        out = _publish(tmp_path, monkeypatch, None, _MON, run_url=url)
    except common.DigestError as err:
        out = f'the run link was refused: {err}'
    assert out == (0, ['PROTEUS weekly digest, 24 November 2026'])


def test_publish_refuses_the_profile_link_of_a_listed_bot(tmp_path, monkeypatch):
    """The bots list of the settings reaches the scan, so a bot with a user account gets no profile link."""
    with pytest.raises(common.DigestError, match=r'^not deposited: \d+ link problems$'):
        _publish(
            tmp_path,
            monkeypatch,
            None,
            _MON,
            prs=[_pr(author='renovate', kind='User')],
            entry=_entry(logins=[]),
            tamper=('The default', '[r](https://github.com/renovate) The default'),
        )


# links and summary


def _nov10():
    blob = json.loads((_DATA / 'window_nov10.json').read_text())
    return blob['collected'], blob['draft']


def test_erebus_is_not_in_the_digest():
    """Erebus.jl is neither collected nor tracked."""
    assert not any('Erebus' in r for r in _VALID['repos'] + list(_VALID['tracked']))


@pytest.mark.parametrize('live', [True, False])
def test_every_author_is_a_profile_link_and_nobody_is_mentioned(live):
    """Each entry links every person who wrote a cited item to the GitHub profile; bots stay code spans."""
    data, dft = _nov10()
    data['prs'].append(_pr('PROTEUS#999', author='dependabot', kind='Bot'))
    dft['entries'].append(
        _entry(section='install', facts=[], prs=['PROTEUS#999'], title='Bot', logins=[])
    )
    body, _ = render.render_body(data, dft, live, 'https://run', _VALID['bots'])
    items = {i['ref']: i for i in data['prs'] + data['releases']}
    for entry in dft['entries']:
        cited = [items[r] for r in entry['prs'] + entry['releases']]
        tail = next(line for line in body.splitlines() if render.links(cited[:1]) in line)
        for item in cited:
            login = item['author']
            want = (
                f'`{login}`'
                if common.is_bot(login, item['author_kind'], _VALID['bots'])
                else f'[{login}](https://github.com/{login})'
            )
            assert want in tail, (entry['title'], want)
    assert not re.search(r'@\w', re.sub(r'<!--.*?-->', '', body, flags=re.S)), (
        'a mention is left'
    )
    urls = render.allowed_urls(data, 'https://run', _VALID['bots'])
    assert render.scan_body(body, urls, []) == []
    assert 'https://github.com/dependabot' not in body, 'a bot got a profile link'
    assert render.scan_body(body + '\n[x](https://github.com/mallory)\n', urls, []) != []


_PAGE = 'https://proteus-framework.org/PROTEUS/Tutorials/core_table.html'


def test_collect_keeps_only_served_docs_pages():
    """Markdown pages under docs/ map to the served .html URL; only a 200 answer keeps a page."""
    files = ['docs/Tutorials/core_table.md', 'docs/gone.md', 'docs/assets/x.svg', 'README.md']
    seen = []

    def status(url):
        seen.append(url)
        return 200 if url == _PAGE else 404

    pages = collect.docs_pages(files, 'https://proteus-framework.org/PROTEUS', status)
    assert pages == [{'path': 'Tutorials/core_table', 'url': _PAGE}]
    assert seen == [_PAGE, 'https://proteus-framework.org/PROTEUS/gone.html']
    assert collect.docs_pages(files, None, status) == []
    assert set(_VALID['docs']) <= set(_VALID['repos'])
    assert _VALID['docs']['FormingWorlds/PROTEUS'] == 'https://proteus-framework.org/PROTEUS'


def test_results_and_capabilities_link_their_served_docs_pages():
    """Results rows and capability entries link the docs pages of their PRs, at most 5; other sections none."""
    data, dft = _nov10()
    by_section = {}
    for entry in dft['entries']:
        by_section.setdefault(entry['section'], entry)
    assert {'results', 'capabilities'} <= set(by_section), sorted(by_section)
    pages = [
        {
            'path': f'How-to/p{i}',
            'url': f'https://proteus-framework.org/PROTEUS/How-to/p{i}.html',
        }
        for i in range(7)
    ]
    for p in data['prs']:
        p['docs'] = pages if p['status'] == 'merged' else []
    body, _ = render.render_body(data, dft, False, 'https://run', _VALID['bots'])
    link = f'[How-to/p0]({pages[0]["url"]})'
    row = next(
        line
        for line in body.splitlines()
        if line.startswith(f'| {render.plain(by_section["results"]["title"])} |')
    )
    assert f'docs: {link}' in row and 'and 2 more pages' in row and 'p5' not in row
    cap = body.split(f'### {render.plain(by_section["capabilities"]["title"])}')[1].split(
        '\n###'
    )[0]
    assert f'Docs: {link}' in cap
    assert any(
        line.startswith('Docs: ') and line.endswith('and 2 more pages.')
        for line in cap.splitlines()
    )
    for key in set(by_section) - {'results', 'capabilities'}:
        part = body.split(f'### {render.plain(by_section[key]["title"])}')[1].split('\n###')[0]
        assert 'ocs:' not in part, key
    urls = render.allowed_urls(data, 'https://run', _VALID['bots'])
    assert render.scan_body(body, urls, []) == []
    bad = body.replace(pages[0]['url'], 'https://proteus-framework.org/PROTEUS/x.html', 1)
    assert render.scan_body(bad, urls, []) != []
    assert check.check(data, dft) == []
    text = f'See {pages[0]["url"]} for details.'
    assert check.check(data, _draft(_entry(text=text))) != []


@pytest.mark.parametrize('live', [True, False])
def test_window_and_repo_summary_open_the_post(live):
    """The window, counts, linked repositories and run link come first; the marker stays last."""
    data, dft = _nov10()
    body, state = render.render_body(data, dft, live, 'https://run', _VALID['bots'], '7')
    blocks = body.split('\n\n')
    first = blocks[1] if blocks[0].startswith('**Dry run') else blocks[0]
    assert (
        first.startswith('Collected between ')
        and first.count('[Workflow run](https://run)') == 1
    )
    for repo in data['repos']:
        assert f'[{repo.split("/")[1]}](https://github.com/{repo})' in first, repo
    assert '\n---\n' not in body and body.count('Collected between') == 1
    assert body.rstrip().splitlines()[-1].startswith('<!-- weekly-digest-state ')
    assert collect.parse_state(body)['until'] == state['until']
    urls = render.allowed_urls(data, 'https://run', _VALID['bots'])
    assert render.scan_body(body, urls, []) == []


_VISIBLE = set('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')
_PATH_CHARS = _VISIBLE | set('_ ./-')


@settings(max_examples=300, deadline=None, derandomize=True)
@given(
    st.text(
        alphabet=st.sampled_from(
            list('aZ5 /|@[]()`<>*_\\#%?.&!;-\u00e9\n\r\t\u2028\u202e\u3164\u00a0')
        ),
        min_size=1,
        max_size=12,
    )
)
def test_any_docs_path_renders_as_one_safe_link(path):
    """A path of any characters is left out, or gives a quoted URL, one table cell and a body that passes the scan."""
    pages = collect.docs_pages([f'docs/{path}.md'], 'https://d.example', lambda url: 200)
    if not (set(path) <= _PATH_CHARS and set(path) & _VISIBLE):
        assert pages == []
        return
    [page] = pages
    assert ' ' not in page['url'] and page['url'].startswith('https://d.example/')
    data = _data(prs=[_pr(docs=[page])])
    body, _ = _render(_draft(_entry()), data, live=True)
    row = next(
        line for line in body.splitlines() if line.startswith('| Smaller default grain size')
    )
    assert row.count('|') == 5, row
    assert '@' not in body
    assert render.scan_body(body, render.allowed_urls(data, 'https://run', []), []) == []


def test_page_status_reads_the_answer_and_never_raises(monkeypatch):
    """One HEAD request: the status of an answer, the code of an HTTP error, the text of a network error."""
    import urllib.error

    calls = []

    class _Ok:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake(req, timeout):
        calls.append((req.get_method(), req.full_url, timeout, req.get_header('User-agent')))
        if 'gone' in req.full_url:
            raise urllib.error.HTTPError(req.full_url, 404, 'Not Found', {}, None)
        if 'down' in req.full_url:
            raise urllib.error.URLError('no route')
        return _NoContent() if 'empty' in req.full_url else _Ok()

    class _NoContent(_Ok):
        status = 204

    monkeypatch.setattr(collect.PAGE_OPENER, 'open', fake)
    assert _PAGE_STATUS('https://d/ok.html') == 200
    assert _PAGE_STATUS('https://d/gone.html') == 404
    assert _PAGE_STATUS('https://d/empty.html') == 204
    assert 'no route' in _PAGE_STATUS('https://d/down.html')
    assert calls[0] == ('HEAD', 'https://d/ok.html', 15, 'weekly-digest') and len(calls) == 4
    for err in (http.client.BadStatusLine('x'), http.client.InvalidURL('bad'), ValueError('v')):

        def raise_it(req, timeout, err=err):
            raise err

        monkeypatch.setattr(collect.PAGE_OPENER, 'open', raise_it)
        try:
            out = _PAGE_STATUS('https://d/x.html')
        except Exception as exc:  # noqa: BLE001
            out = exc
        assert isinstance(out, str), repr(out)


def test_a_deleted_author_is_unknown_and_gets_no_link():
    """A pull request of a deleted account names its author as unknown, with no profile link."""
    data = _data(prs=[_pr(author=None, kind=None)])
    body, _ = _render(_draft(_entry(logins=[])), data, live=True)
    assert 'by unknown |' in body and 'https://github.com/None' not in body
    urls = render.allowed_urls(data, 'https://run', [])
    assert not any(u.startswith('https://github.com/None') for u in urls)
    assert render.scan_body(body, urls, []) == []


_PAGE_STATUS = collect.page_status
_OPENER = collect.PAGE_OPENER


@pytest.fixture(autouse=True)
def _no_docs_requests(monkeypatch):
    """No test reaches a docs site: every page is unreachable unless the test stubs the request."""
    monkeypatch.setattr(collect, 'page_status', lambda url: 'no network in tests')
    monkeypatch.setattr(collect.PAGE_OPENER, 'open', _refuse_network)


def _refuse_network(req, *args, **kwargs):
    raise AssertionError(f'a test asked the network for {getattr(req, "full_url", req)}')


_LATER = {'since': '2026-10-01T00:00:00Z', 'until': '2026-11-18T00:00:00Z'}


def _collect_janus(docs):
    mors = _janus()
    mors['repository']['pullRequests']['nodes'] = []
    mors['repository']['releases']['nodes'] = []
    settings_ = {**_VALID, 'repos': ['FormingWorlds/JANUS', 'FormingWorlds/MORS'], 'docs': docs}
    return collect.collect(_FakeGH([_janus(), mors]), settings_, _LATER)


def test_collect_links_the_served_pages_of_merged_prs_only(monkeypatch):
    """Merged PRs of a repository with a site get their pages, each URL asked once; open PRs get none."""
    seen = []
    monkeypatch.setattr(collect, 'page_status', lambda url: seen.append(url) or 200)
    out = _collect_janus({'FormingWorlds/JANUS': 'https://d.example/J'})
    docs = {p['ref']: [d['path'] for d in p['docs']] for p in out['prs']}
    assert docs == {
        'JANUS#105': [],
        'JANUS#104': [],
        'JANUS#94': ['Explanations/model'],
        'JANUS#103': ['Explanations/model', 'Tutorials/first_run', 'Validation/solve_pt'],
    }
    assert sorted(seen) == [
        'https://d.example/J/Explanations/model.html',
        'https://d.example/J/Tutorials/first_run.html',
        'https://d.example/J/Validation/solve_pt.html',
    ]
    seen.clear()
    assert all(p['docs'] == [] for p in _collect_janus({})['prs']) and seen == []


def test_a_site_that_fails_once_gets_no_more_requests(monkeypatch):
    """After a network error on a docs site, the other pages of that site are left out unasked."""
    seen = []
    monkeypatch.setattr(collect, 'page_status', lambda url: seen.append(url) or 'timed out')
    out = _collect_janus({'FormingWorlds/JANUS': 'https://d.example/J'})
    assert len(seen) == 1 and all(p['docs'] == [] for p in out['prs'])


def test_docs_pages_keep_only_a_200_answer_and_log_the_rest(capsys):
    """500, 301, 404 and an error text leave a page out, each with a log line; only 200 keeps it."""
    answers = {'a': 200, 'b': 404, 'c': 500, 'd': 301, 'e': 'timed out'}
    files = [f'docs/{k}.md' for k in answers]
    pages = collect.docs_pages(files, 'https://d.x', lambda url: answers[url[12]])
    assert pages == [{'path': 'a', 'url': 'https://d.x/a.html'}]
    log = capsys.readouterr().out
    for k in 'bcde':
        assert f'Docs page left out: https://d.x/{k}.html answered {answers[k]}' in log


@pytest.mark.parametrize(
    ('n', 'tail'),
    [(0, None), (1, None), (5, None), (6, 'and 1 more page'), (7, 'and 2 more pages')],
)
def test_docs_links_cap_and_count(n, tail):
    """Up to 5 pages are linked; more pages end in a count with the right plural."""
    pr = _pr(docs=[{'path': f'p{i}', 'url': f'https://d.x/p{i}.html'} for i in range(n)])
    text = render.docs_links([pr])
    assert text.count('](https://d.x/') == min(n, render.MAX_DOCS)
    assert text.endswith(tail) if tail else 'more page' not in text, text


@pytest.mark.parametrize(
    ('merged', 'opened', 'rels'), list(itertools.product((0, 1, 2), repeat=3))
)
def test_summary_counts_take_the_noun_of_their_number(merged, opened, rels):
    """Each count of 0, 1 or 2 merged and open pull requests and releases reads with its own noun."""
    prs = [_pr(ref=f'PROTEUS#{i}') for i in range(merged)]
    prs += [_pr(ref=f'PROTEUS#{90 + i}', status='open') for i in range(opened)]
    data = _data(prs=prs, releases=[{'ref': f'r{i}'} for i in range(rels)])
    first = render.summary(data, 'https://run')
    noun = {0: 's', 1: '', 2: 's'}
    assert (
        f' from {merged} merged pull request{noun[merged]}, {opened} open pull request{noun[opened]}'
        f' and {rels} release{noun[rels]} in [PROTEUS]('
    ) in first


@pytest.mark.parametrize(
    ('kept', 'cut', 'read'),
    [
        (0, 0, 'the text of every pull request'),
        (1, 0, 'the text of every pull request'),
        (2, 0, 'the text of every pull request'),
        (0, 1, 'only the title of the pull request'),
        (0, 2, 'only the titles of the 2 pull requests'),
        (
            1,
            1,
            'the body of the largest pull request and only the title of the other pull request',
        ),
        (1, 2, 'the body of the largest pull request and only the titles of the other 2'),
        (
            2,
            1,
            'the bodies of the 2 largest pull requests and only the title of the other pull request',
        ),
        (2, 2, 'the bodies of the 2 largest pull requests and only the titles of the other 2'),
    ],
)
def test_summary_names_the_bodies_read_with_the_noun_of_their_number(kept, cut, read):
    """The sentence on the bodies the model read is right for 0, 1 and 2 kept and cut pull requests."""
    first = render.summary({**_data(), 'bodies_kept': kept, 'bodies_cut': cut}, 'https://run')
    assert f' The model read {read}. [Workflow run](https://run).' in first


@pytest.mark.parametrize(
    ('n', 'entry', 'warning'),
    [
        (0, '0 entries', '0 warnings'),
        (1, '1 entry', '1 warning'),
        (2, '2 entries', '2 warnings'),
    ],
)
def test_count_takes_the_noun_of_its_number(n, entry, warning):
    """One takes the singular noun, 0 and 2 the plural."""
    assert common.count(n, 'entry', 'entries') == entry
    assert common.count(n, 'warning') == warning


def test_pr_query_asks_the_change_type_of_each_file():
    """The query names the change type of each file, so a deleted docs page can be skipped."""
    assert 'files(first: 100) { totalCount nodes { path changeType } }' in collect.PR_QUERY


def test_a_page_name_with_a_space_is_asked_with_percent_20():
    """A space in a page name becomes %20 in the URL that is asked and linked."""
    asked = []
    pages = collect.docs_pages(
        ['docs/My Page.md'], 'https://d.x', lambda u: asked.append(u) or 200
    )
    assert asked == ['https://d.x/My%20Page.html']
    assert pages == [{'path': 'My Page', 'url': 'https://d.x/My%20Page.html'}]


def test_an_unquoted_space_fails_in_http_client_before_a_socket(monkeypatch):
    """http.client refuses a URL with a space before it opens a socket; page_status returns the error."""
    monkeypatch.setattr(collect, 'PAGE_OPENER', urllib.request.build_opener(collect.NoRedirect))
    monkeypatch.setattr(socket, 'create_connection', _refuse_network)
    assert _PAGE_STATUS('https://d.x/My Page.html').startswith('InvalidURL: ')


class _ServedSocket:
    """A socket that takes the request and answers 200 with no body."""

    def sendall(self, data):
        pass

    def makefile(self, mode):
        return io.BytesIO(b'HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n')

    def close(self):
        pass


class _ServedConnection(http.client.HTTPConnection):
    """http.client checks and writes the request as usual, with no network."""

    def connect(self):
        self.sock = _ServedSocket()


class _ServedSite(urllib.request.HTTPHandler):
    def http_open(self, req):
        return self.do_open(_ServedConnection, req)


def test_a_page_name_with_a_space_leaves_the_other_pages_of_its_site_asked(monkeypatch):
    """Through http.client, a page with a space in its name is served, and so are the others of the site."""
    monkeypatch.setattr(collect, 'page_status', _PAGE_STATUS)
    monkeypatch.setattr(
        collect, 'PAGE_OPENER', urllib.request.build_opener(collect.NoRedirect, _ServedSite())
    )
    janus = _janus()
    pr = next(n for n in janus['repository']['pullRequests']['nodes'] if n['number'] == 103)
    pr['files']['nodes'].insert(0, {'path': 'docs/My Page.md', 'changeType': 'ADDED'})
    settings_ = {
        **_VALID,
        'repos': ['FormingWorlds/JANUS'],
        'docs': {'FormingWorlds/JANUS': 'http://d.x'},
    }
    out = collect.collect(_FakeGH([janus]), settings_, _LATER)
    rec = next(p for p in out['prs'] if p['ref'] == 'JANUS#103')
    assert [d['url'] for d in rec['docs']][0] == 'http://d.x/My%20Page.html'
    assert len(rec['docs']) == 4
    assert out['docs_left_out'] == {}


def test_a_listed_bot_with_a_user_account_gets_no_profile_link():
    """A login in the bots list is a code span even when GitHub marks it as a user."""
    data = _data(prs=[_pr(author='renovate', kind='User')])
    body, _ = _render(_draft(_entry(logins=[])), data, live=True, bots=('renovate',))
    assert 'by `renovate` |' in body
    urls = render.allowed_urls(data, 'https://run', ['renovate'])
    assert 'https://github.com/renovate' not in urls


def test_repository_link_text_is_escaped():
    """A repository name with markdown characters shows as plain link text."""
    data = {**_data(), 'repos': ['A/b_c*d']}
    first = render.summary(data, 'https://run')
    assert '[b\\_c\\*d](' in first
    assert render.scan_body(first, render.allowed_urls(data, 'https://run', []), []) == []


def test_a_failed_site_leaves_other_sites_on_its_host_asked(monkeypatch):
    """A network error on one site stops only that site; another site of the same host is still asked."""
    seen = []

    def answer(url):
        seen.append(url)
        return 'timed out' if '/J/' in url else 200

    monkeypatch.setattr(collect, 'page_status', answer)
    settings_ = {
        **_VALID,
        'repos': ['FormingWorlds/JANUS', 'FormingWorlds/MORS'],
        'docs': {
            'FormingWorlds/JANUS': 'https://d.example/J',
            'FormingWorlds/MORS': 'https://d.example/M',
        },
    }
    out = collect.collect(_FakeGH([_janus(), _janus()]), settings_, _LATER)
    docs = {p['ref']: len(p['docs']) for p in out['prs'] if p['status'] == 'merged'}
    assert docs == {'JANUS#94': 0, 'JANUS#103': 0, 'MORS#94': 1, 'MORS#103': 3}
    assert sum('/J/' in u for u in seen) == 1


def test_an_http_error_answer_does_not_stop_the_site(monkeypatch):
    """A 404 is an answer, not a network error: the next pages of the site are still asked and kept."""
    seen = []
    monkeypatch.setattr(
        collect, 'page_status', lambda url: seen.append(url) or (404 if len(seen) == 1 else 200)
    )
    out = _collect_janus({'FormingWorlds/JANUS': 'https://d.example/J'})
    assert len(seen) == 3
    linked = sorted(d['path'] for p in out['prs'] for d in p['docs'])
    assert linked == ['Tutorials/first_run', 'Validation/solve_pt']


def test_page_status_never_raises_on_a_malformed_url():
    """A URL that urllib cannot build a request from gives an error text, not an exception."""
    assert isinstance(_PAGE_STATUS('https://[bad/x.html'), str)
    assert isinstance(_PAGE_STATUS('nourl'), str)


@pytest.mark.parametrize(
    'char',
    list(':~$"\'{}^+,;&!#%?*<>@[]()|`\\')
    + ['\n', '\r', '\t', '\u2028', '\u202e', '\u200b', '\ufeff'],
)
def test_docs_path_with_a_markup_or_control_character_is_left_out(char):
    """Each character outside letters, digits, _, space, ., / and - leaves the page out unasked."""
    asked = []
    pages = collect.docs_pages([f'docs/a{char}b.md', 'docs/.md'], 'https://d.x', asked.append)
    assert pages == [] and asked == []


def test_link_text_holds_no_line_break_or_invisible_character():
    """Link text of any origin is one line with no control, format or line-separator character."""
    text = render.link_text('a\nb\r\tc\u2028d\u202ee\u200bf')
    assert text == 'a b c d e f', repr(text)


@pytest.mark.parametrize(
    'char', ['\x00', '\x1b', '\x7f', '\u200b', '\u202e', '\u2028', '\u2029']
)
def test_link_text_folds_each_control_and_format_character(char):
    """A control, format or line-separator character becomes one space."""
    assert render.link_text(f'a{char}b') == 'a b'


@pytest.mark.parametrize('name', [' ', '  ', '\u3164', '\u00e9t\u00e9', 'a\u00a0b', '_', '-'])
def test_docs_page_with_no_visible_ascii_name_is_left_out(name):
    """A page name must be ASCII letters, digits, _, space, ., / and - with a letter or digit in it."""
    asked = []
    assert collect.docs_pages([f'docs/{name}.md'], 'https://d.x', asked.append) == []
    assert asked == []


@settings(max_examples=500, deadline=None, derandomize=True)
@given(st.text(max_size=20))
def test_link_text_of_any_text_is_one_trimmed_line_with_escaped_markup(text):
    """Any text gives link text with no invisible character, no @ or pipe, no outer space, markup escaped."""
    out = render.link_text(text)
    assert not any(unicodedata.category(c) in ('Cc', 'Cf', 'Zl', 'Zp') for c in out)
    assert '@' not in out and '|' not in out and out == out.strip()
    assert not re.search(r'(?<!\\)[\[\]()`<>*_]', out.replace('\\\\', '')), out


def test_publish_refuses_a_body_that_mentions_a_cited_author(tmp_path, monkeypatch):
    """An @mention of a real author is refused too: the post notifies nobody."""
    with pytest.raises(common.DigestError, match=r'^not deposited: \d+ link problems$'):
        _publish(
            tmp_path, monkeypatch, None, _MON, tamper=('The default', '@alice The default')
        )


class _StubSite(urllib.request.HTTPHandler):
    """Docs site with no socket: /moved.html answers 301 to /ok.html, /ok.html answers 200."""

    def __init__(self):
        super().__init__()
        self.asked = []

    def http_open(self, req):
        path = urllib.parse.urlsplit(req.full_url).path
        self.asked.append((req.get_method(), path))
        headers = email.message.Message()
        headers['Location'] = '/ok.html'
        code = 200 if path == '/ok.html' else 301
        resp = urllib.response.addinfourl(io.BytesIO(b''), headers, req.full_url, code)
        resp.msg = 'OK' if code == 200 else 'Moved Permanently'
        return resp


@pytest.mark.parametrize(
    ('handler', 'code', 'asked'),
    [
        (
            urllib.request.HTTPRedirectHandler,
            200,
            [('HEAD', '/moved.html'), ('GET', '/ok.html')],
        ),
        (collect.NoRedirect, 301, [('HEAD', '/moved.html')]),
    ],
)
def test_a_redirect_is_not_a_served_page(monkeypatch, handler, code, asked):
    """The stock handler follows the redirect to a 200; the opener of the digest gives the 301 back."""
    site = _StubSite()
    monkeypatch.setattr(collect, 'PAGE_OPENER', urllib.request.build_opener(handler, site))
    assert _PAGE_STATUS('http://d.x/moved.html') == code
    assert site.asked == asked
    assert any(isinstance(h, collect.NoRedirect) for h in _OPENER.handlers)


def test_collect_main_reads_no_pull_request_state(tmp_path, monkeypatch):
    """collect.py makes no request for pull requests named in an earlier state marker."""
    monkeypatch.setattr(collect, 'GitHub', lambda: 'gh')
    monkeypatch.setattr(
        collect,
        'window_state',
        lambda *a: {'until': '2026-11-10T00:00:00Z', 'announced_open': ['PROTEUS#900']},
    )
    monkeypatch.setattr(
        collect, 'collect', lambda gh, s, w: {'window': w, 'prs': [], 'releases': []}
    )
    out = tmp_path / 'c.json'
    assert collect.main(['--out', str(out), '--until', '2026-11-17']) == 0
    assert 'still_open' not in json.loads(out.read_text())


def test_intro_names_the_meeting_workflow_and_links_both_repositories():
    """The intro names the meeting workflow that writes the digest and the scripts it runs."""
    body, _ = _render(_draft(_entry()), live=True)
    assert (
        'by the meeting workflow `weekly-dev-meeting.yml` of [Interra-Project/collaboration]'
        '(https://github.com/Interra-Project/collaboration) with the scripts of '
        '[FormingWorlds/PROTEUS](https://github.com/FormingWorlds/PROTEUS) from' in body
    )
    data = _data()
    body, _ = render.render_body(data, _draft(_entry()), True, 'https://run', [])
    assert render.scan_body(body, render.allowed_urls(data, 'https://run', []), []) == []


def test_collect_counts_the_left_out_docs_pages_per_site(monkeypatch):
    """Each site with pages left out gets its count, so a wrong base or a timeout shows."""
    monkeypatch.setattr(collect, 'page_status', lambda url: 404 if 'first_run' in url else 200)
    out = _collect_janus({'FormingWorlds/JANUS': 'https://d.example/J'})
    assert out['docs_left_out'] == {'https://d.example/J': 1}
    monkeypatch.setattr(collect, 'page_status', lambda url: 200)
    assert _collect_janus({'FormingWorlds/JANUS': 'https://d.example/J'})['docs_left_out'] == {}


def test_collect_main_writes_the_left_out_docs_pages_to_the_summary(tmp_path, monkeypatch):
    """The job summary names each docs site with pages left out, and how many."""
    monkeypatch.setattr(collect, 'GitHub', lambda: 'gh')
    left = {'https://d.example/J': 2}
    monkeypatch.setattr(
        collect,
        'collect',
        lambda gh, s, w: {'window': w, 'prs': [], 'releases': [], 'docs_left_out': left},
    )
    out, summary = tmp_path / 'c.json', tmp_path / 's.md'
    args = ['--out', str(out), '--since', '2026-09-01', '--until', '2026-09-30']
    assert collect.main([*args, '--summary', str(summary)]) == 0
    assert (
        summary.read_text() == '<pre>\nDocs pages left out of https://d.example/J: 2\n</pre>\n'
    )


def test_a_deleted_docs_page_is_not_asked_or_linked(monkeypatch):
    """A page the pull request deletes gets no request and no link; its path stays in the files."""
    asked = []
    monkeypatch.setattr(collect, 'page_status', lambda url: asked.append(url) or 200)
    janus = _janus()
    pr = next(n for n in janus['repository']['pullRequests']['nodes'] if n['number'] == 103)
    gone = next(f for f in pr['files']['nodes'] if f['path'] == 'docs/Tutorials/first_run.md')
    gone['changeType'] = 'DELETED'
    settings_ = {
        **_VALID,
        'repos': ['FormingWorlds/JANUS'],
        'docs': {'FormingWorlds/JANUS': 'https://d.x'},
    }
    out = collect.collect(_FakeGH([janus]), settings_, _LATER)
    rec = next(p for p in out['prs'] if p['ref'] == 'JANUS#103')
    assert [d['path'] for d in rec['docs']] == ['Explanations/model', 'Validation/solve_pt']
    assert 'docs/Tutorials/first_run.md' in rec['files']
    assert not any('first_run' in u for u in asked)
    assert out['docs_left_out'] == {}


def test_collect_main_writes_no_summary_when_nothing_is_left_out(tmp_path, monkeypatch):
    """With no pull request dropped and no docs page left out, the job summary is not touched."""
    monkeypatch.setattr(collect, 'GitHub', lambda: 'gh')
    monkeypatch.setattr(
        collect,
        'collect',
        lambda gh, s, w: {'window': w, 'prs': [], 'releases': [], 'docs_left_out': {}},
    )
    out, summary = tmp_path / 'c.json', tmp_path / 's.md'
    args = ['--out', str(out), '--since', '2026-09-01', '--until', '2026-09-30']
    assert collect.main([*args, '--summary', str(summary)]) == 0
    assert not summary.exists()


def test_a_page_left_out_in_two_pull_requests_counts_once(monkeypatch):
    """JANUS#94 and JANUS#103 both change docs/Explanations/model.md: 1 page left out, not 2."""
    monkeypatch.setattr(
        collect, 'page_status', lambda url: 404 if 'Explanations/model' in url else 200
    )
    out = _collect_janus({'FormingWorlds/JANUS': 'https://d.example/J'})
    assert out['docs_left_out'] == {'https://d.example/J': 1}


_KINDS = ['ADDED', 'DELETED', 'RENAMED', 'COPIED', 'MODIFIED', 'CHANGED']
_FILES = st.lists(
    st.tuples(st.sampled_from('abcd'), st.sampled_from(_KINDS)),
    max_size=5,
    unique_by=lambda f: f[0],
)


_ANSWERS = st.dictionaries(
    st.sampled_from('abcd'), st.sampled_from([200, 404, 'TimeoutError: t'])
)


@settings(max_examples=300, deadline=None, derandomize=True)
@given(_FILES, _FILES, _ANSWERS)
def test_left_out_count_and_deleted_pages_over_any_file_list(first, second, answers):
    """Each page is asked at most once and never when deleted; a page that answered 200 is linked
    wherever it is changed; the site count is the unique changed pages that never answered 200."""
    janus, asked, by_pr = _janus(), [], {94: first, 103: second}
    for node in janus['repository']['pullRequests']['nodes']:
        files = by_pr.get(node['number'], [])
        node['files'] = {
            'totalCount': len(files),
            'nodes': [{'path': f'docs/{n}.md', 'changeType': k} for n, k in files],
        }

    def status(url):
        asked.append(url[len('https://d.x/') : -len('.html')])
        return answers.get(asked[-1], 404)

    settings_ = {
        **_VALID,
        'repos': ['FormingWorlds/JANUS'],
        'docs': {'FormingWorlds/JANUS': 'https://d.x'},
    }
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(collect, 'page_status', status)
        out = collect.collect(_FakeGH([janus]), settings_, _LATER)
    live = {n for n, k in first + second if k != 'DELETED'}
    served = {n for n in asked if answers.get(n) == 200}
    assert len(asked) == len(set(asked)) and set(asked) <= live
    assert out['docs_left_out'] == (
        {'https://d.x': len(live - served)} if live - served else {}
    )
    for p in out['prs']:
        files = by_pr.get(p['number'], [])
        want = (
            [n for n, k in files if k != 'DELETED' and n in served]
            if p['status'] == 'merged'
            else []
        )
        assert [d['path'] for d in p['docs']] == want


def test_a_served_page_stays_served_after_a_network_error_on_its_site(monkeypatch):
    """JANUS#94 links x, then y times out; JANUS#103 still links x from its answer, and only y counts."""
    asked = []
    monkeypatch.setattr(
        collect,
        'page_status',
        lambda url: asked.append(url) or (200 if '/x.' in url else 'TimeoutError: t'),
    )
    janus = _janus()
    for node in janus['repository']['pullRequests']['nodes']:
        names = {94: 'xy', 103: 'x'}.get(node['number'], '')
        node['files'] = {
            'totalCount': len(names),
            'nodes': [{'path': f'docs/{n}.md', 'changeType': 'MODIFIED'} for n in names],
        }
    settings_ = {
        **_VALID,
        'repos': ['FormingWorlds/JANUS'],
        'docs': {'FormingWorlds/JANUS': 'https://d.x'},
    }
    out = collect.collect(_FakeGH([janus]), settings_, _LATER)
    docs = {
        p['ref']: [d['path'] for d in p['docs']] for p in out['prs'] if p['status'] == 'merged'
    }
    assert docs == {'JANUS#94': ['x'], 'JANUS#103': ['x']}
    assert asked == ['https://d.x/x.html', 'https://d.x/y.html']
    assert out['docs_left_out'] == {'https://d.x': 1}


def test_docs_links_keep_two_pages_with_one_path_on_two_sites():
    """Pages are told apart by URL, so the same page path on two docs sites gives 2 links."""
    items = [
        {'docs': [{'path': 'Reference/index', 'url': 'https://a.x/Reference/index.html'}]},
        {'docs': [{'path': 'Reference/index', 'url': 'https://b.x/Reference/index.html'}]},
    ]
    assert render.docs_links(items) == (
        '[Reference/index](https://a.x/Reference/index.html), '
        '[Reference/index](https://b.x/Reference/index.html)'
    )


def test_check_main_counts_two_entries_in_the_plural(tmp_path, capsys):
    """The count line of a draft with 2 failures in 2 entries reads with plural nouns."""
    src, bad = tmp_path / 'c.json', tmp_path / 'bad.json'
    src.write_text(json.dumps(_data()))
    bad.write_text(json.dumps(_draft(_entry(title='x' * 400), _entry(title='y' * 400))))
    assert check.main([str(src), str(bad)]) == 1
    assert capsys.readouterr().out.splitlines()[-1] == '2 failures and 0 warnings in 2 entries'


# commits of a repository without pull requests

PALEOS = 'maraattia/PALEOS'


def _oid(i):
    return f'{0xABC0000 + i:x}'.ljust(40, '0')


def _cnode(oid, committed, parents=1, authored=None, login='maraattia', headline='h', body=''):
    return {
        'oid': oid,
        'url': f'https://github.com/{PALEOS}/commit/{oid}',
        'committedDate': committed,
        'authoredDate': authored or committed,
        'messageHeadline': headline,
        'messageBody': body,
        'additions': 5,
        'deletions': 2,
        'parents': {'totalCount': parents, 'nodes': [{'oid': f'p{oid}'}] * parents},
        'author': {
            'user': {'login': login, '__typename': 'User'} if login else None,
        },
    }


def _cpage(nodes, total=None, private=False, releases=()):
    history = {'totalCount': len(nodes) if total is None else total, 'nodes': nodes}
    return {
        'repository': {
            'isPrivate': private,
            'isArchived': False,
            'defaultBranchRef': {'target': {'history': history}},
            'releases': {'nodes': list(releases)},
        }
    }


def _rnode(tag, published):
    return {
        'tagName': tag,
        'name': None,
        'url': 'u',
        'publishedAt': published,
        'isDraft': False,
        'isPrerelease': False,
        'description': 'd',
        'author': {'login': 'maraattia', '__typename': 'User'},
    }


def _commit(ref='PALEOS:c1', author='maraattia', **extra):
    return {
        'ref': ref,
        'repo': PALEOS,
        'oid': _oid(1),
        'url': f'https://github.com/{PALEOS}/commit/{_oid(1)}',
        'title': 'Share one consistency check across 3 table generators',
        'body': 'Each generator runs it before it writes a table.',
        'author': author,
        'author_kind': 'User',
        'committed_at': '2026-09-10T00:00:00Z',
        'size': 339,
        'files': [],
        'deleted': [],
        'files_truncated': False,
        'merge_oid': _oid(1),
        'parent_oid': 'p1',
        **extra,
    }


def _cdata(**over):
    data = _data(**over)
    data['repos'] = [*data['repos'], PALEOS]
    data['commits'], data['commits_left_out'] = [_commit()], {}
    return data


def _centry(**over):
    return _entry(
        **{
            'section': 'capabilities',
            'prs': [],
            'facts': [],
            'commits': ['PALEOS:c1'],
            'logins': ['maraattia'],
            'title': 'One consistency check',
            'text': 'The table generators share one check.',
            **over,
        }
    )


@pytest.mark.parametrize(
    ('key', 'bad'),
    [('commits_only', v) for v in (PALEOS, [3], ['a/b'], None)]
    + [
        ('max_commits', v)
        for v in (0, -1, 101, True, 1.5, '5', float('nan'), float('inf'), None)
    ],
)
def test_settings_reject_bad_commit_settings(key, bad):
    """commits_only is a list of listed repositories; max_commits is an int from 1 to 100."""
    with pytest.raises(common.DigestError, match=key):
        common.validate_settings({**_VALID, key: bad})


@settings(max_examples=200, deadline=None)
@given(st.integers(-1000, 1000))
@example(0)
@example(1)
@example(100)
@example(101)
def test_settings_take_max_commits_from_1_to_100(n):
    """Every int from 1 to 100 is a valid cap, and no other int."""
    try:
        out = common.validate_settings({**_VALID, 'max_commits': n})['max_commits']
    except common.DigestError as err:
        out = str(err)
    assert (out == n) == (1 <= n <= 100)


def test_settings_list_paleos_as_a_repository_without_pull_requests():
    """PALEOS is read by its commits, with a cap of 100 and no docs site."""
    assert PALEOS in _VALID['repos'] and _VALID['commits_only'] == [PALEOS]
    assert _VALID['max_commits'] == 100 and PALEOS not in _VALID['docs']


@pytest.mark.parametrize(
    ('node', 'kept'),
    [
        (_cnode(_oid(1), SINCE), True),
        (_cnode(_oid(1), '2026-09-29T23:59:59Z'), True),
        (_cnode(_oid(1), UNTIL), False),
        (_cnode(_oid(1), '2026-08-31T23:59:59Z'), False),
        (_cnode(_oid(1), '2026-09-10T00:00:00Z', parents=2), False),
        (_cnode(_oid(1), '2026-09-10T00:00:00Z', authored='2026-08-01T00:00:00Z'), True),
        (_cnode(_oid(1), UNTIL, authored='2026-09-10T00:00:00Z'), False),
    ],
)
def test_commit_record_takes_the_commit_date_and_drops_merges(node, kept):
    """A commit counts by its commit date in [since, until), also after a rebase; a merge commit is left out."""
    rec = collect.commit_record(PALEOS, node, SINCE, UNTIL)
    assert (rec is not None) == kept
    if kept:
        assert (rec['oid'], rec['parent_oid'], rec['size']) == (node['oid'], f'p{_oid(1)}', 7)
        assert (rec['author'], rec['author_kind'], rec['url']) == (
            'maraattia',
            'User',
            node['url'],
        )
        assert rec['committed_at'] == node['committedDate'] and rec['merge_oid'] == node['oid']


@pytest.mark.parametrize(
    ('stamp', 'utc'),
    [
        ('2026-09-30T00:30:00+01:00', '2026-09-29T23:30:00Z'),
        ('2026-09-01T00:30:00+01:00', None),
        ('2026-09-29T20:00:00-05:00', None),
    ],
)
def test_commit_record_compares_the_commit_date_in_utc(stamp, utc):
    """A commit date with an offset is placed by its UTC time and stored in UTC."""
    rec = collect.commit_record(PALEOS, _cnode(_oid(1), stamp), SINCE, UNTIL)
    assert (rec['committed_at'] if rec else None) == utc


def test_commit_record_without_an_account_or_a_parent():
    """A git author with no account has no login; a root commit has no parent."""
    rec = collect.commit_record(
        PALEOS, _cnode(_oid(1), SINCE, parents=0, login=None), SINCE, UNTIL
    )
    assert (rec['author'], rec['author_kind'], rec['parent_oid']) == (None, None, None)


def test_collect_commits_numbers_by_commit_date_and_reads_files():
    """Refs count up from the oldest commit date; each kept commit gets its file list."""
    nodes = [
        _cnode(_oid(1), '2026-09-20T00:00:00Z'),
        _cnode(_oid(2), '2026-09-12T00:00:00Z', parents=2),
        _cnode(_oid(9), '2026-09-05T00:00:00+02:00', authored='2026-08-01T00:00:00Z'),
    ]
    files = {
        _oid(1): [
            {'filename': 'pyproject.toml', 'status': 'modified'},
            {'filename': 'old.py', 'status': 'removed'},
        ]
    }
    gh = _FakeGH([_cpage(nodes, total=5)], commit_files=files)
    window = {'since': SINCE, 'until': UNTIL}
    commits, releases, left = collect.collect_commits(gh, PALEOS, window, 3)
    assert [(c['ref'], c['oid']) for c in commits] == [
        ('PALEOS:c1', _oid(9)),
        ('PALEOS:c2', _oid(1)),
    ]
    assert commits[1]['files'] == ['pyproject.toml', 'old.py']
    assert (commits[1]['deleted'], commits[0]['files']) == (['old.py'], [])
    assert not commits[1]['files_truncated']
    assert gh.queries == [
        {'owner': 'maraattia', 'name': 'PALEOS', 'since': SINCE, 'until': UNTIL, 'max': 3}
    ]
    assert gh.asked == [(PALEOS, _oid(9)), (PALEOS, _oid(1))]
    assert (releases, left) == ([], 2)


def test_collect_commits_keeps_the_parent_order_on_one_commit_date():
    """A rebased stack shares one commit date; the parent, later in the history, comes first."""
    stamp = '2026-09-10T00:00:00Z'
    nodes = [_cnode(_oid(1), stamp), _cnode(_oid(9), stamp), _cnode(_oid(5), stamp)]
    commits, _, _ = collect.collect_commits(
        _FakeGH([_cpage(nodes)]), PALEOS, {'since': SINCE, 'until': UNTIL}, 9
    )
    assert [c['oid'] for c in commits] == [_oid(5), _oid(9), _oid(1)]


def test_collect_commits_returns_the_releases_of_the_window():
    """A repository without pull requests still gives its releases of the window."""
    page = _cpage([], releases=[_rnode('1.0.0', SINCE), _rnode('0.9.0', UNTIL)])
    _, releases, _ = collect.collect_commits(
        _FakeGH([page]), PALEOS, {'since': SINCE, 'until': UNTIL}, 9
    )
    assert [r and r['ref'] for r in releases] == ['PALEOS@1.0.0']


def test_collect_commits_marks_a_full_file_page_as_cut():
    """The REST answer gives at most 300 files; a full page marks the list as cut."""
    files = {_oid(1): [{'filename': f'f{i}', 'status': 'added'} for i in range(300)]}
    gh = _FakeGH([_cpage([_cnode(_oid(1), SINCE)])], commit_files=files)
    commits, _, left = collect.collect_commits(gh, PALEOS, {'since': SINCE, 'until': UNTIL}, 9)
    assert commits[0]['files_truncated'] and len(commits[0]['files']) == 300 and left == 0


@pytest.mark.parametrize(
    'page',
    [
        {'repository': None},
        _cpage([], private=True),
        {'repository': {**_cpage([])['repository'], 'isArchived': True}},
        {'repository': {**_cpage([])['repository'], 'defaultBranchRef': None}},
    ],
)
def test_collect_commits_refuses_a_private_missing_or_empty_repository(page):
    """No public default branch is an error, as for a repository with pull requests."""
    try:
        collect.collect_commits(_FakeGH([page]), PALEOS, {'since': SINCE, 'until': UNTIL}, 100)
        err = None
    except Exception as exc:
        err = exc
    assert isinstance(err, common.DigestError), repr(err)
    assert 'PALEOS is not a public, active repository' in str(err)


def test_commit_query_asks_the_history_of_the_default_branch():
    """The query reads commit dates, parents and authors of the default branch, and the releases."""
    query = ' '.join(collect.COMMIT_QUERY.split())
    for part in (
        'defaultBranchRef { target { ... on Commit { history(since: $since, until: $until, first: $max)',
        'oid url committedDate messageHeadline messageBody additions deletions',
        'parents(first: 2) { totalCount nodes { oid } }',
        'author { user { login __typename } }',
        'isPrivate isArchived defaultBranchRef { target {',
        'releases(first: 20, orderBy: {field: CREATED_AT, direction: DESC})',
    ):
        assert query.count(part) == 1, part


def test_github_commit_files_reads_the_rest_answer(monkeypatch):
    """One REST call per commit gives its files; a missing commit gives none."""
    seen = []

    def fake(self, url, data=None, accept=None, retry=True):
        seen.append(url)
        return json.dumps({'files': [{'filename': 'a', 'status': 'added'}]}).encode()

    monkeypatch.setattr(common.GitHub, '_request', fake)
    assert common.GitHub('t').commit_files(PALEOS, 'abc') == [
        {'filename': 'a', 'status': 'added'}
    ]
    assert seen == ['https://api.github.com/repos/maraattia/PALEOS/commits/abc']
    monkeypatch.setattr(common.GitHub, '_request', lambda *a, **k: None)
    assert common.GitHub('t').commit_files(PALEOS, 'abc') is None


def test_collect_reads_a_commits_only_repository_by_its_commits():
    """A commits-only repository gets no pull-request query; its commit text is cleaned and cut."""
    settings_ = {
        **_VALID,
        'repos': ['FormingWorlds/JANUS', PALEOS],
        'commits_only': [PALEOS],
        'max_commits': 2,
        'body_chars': 20,
    }
    window = {'since': '2026-11-01T00:00:00Z', 'until': '2026-11-18T00:00:00Z'}
    node = _cnode(
        _oid(1),
        '2026-11-05T00:00:00Z',
        headline='Fix <b>iron</b> @bob',
        body='Ask @bob, see https://x.y/z ' + 'x' * 40,
    )
    gh = _FakeGH(
        [_janus(), _cpage([node], total=4, releases=[_rnode('1.0.0', window['since'])])]
    )
    try:
        out = collect.collect(gh, settings_, window)
    except Exception as err:
        out = repr(err)
    assert isinstance(out, dict), out
    assert gh.queries[1]['max'] == 2 and 'PALEOS@1.0.0' in [r['ref'] for r in out['releases']]
    assert [c['ref'] for c in out['commits']] == ['PALEOS:c1']
    got = out['commits'][0]
    assert got['title'] == 'Fix iron bob' and got['body'] == 'Ask bob, see xxxxxxx'
    assert 'raw_body' not in got and out['commits_left_out'] == {PALEOS: 3}
    assert [p['ref'] for p in out['prs']] == ['JANUS#105', 'JANUS#104', 'JANUS#103']
    out = collect.collect(_FakeGH([_janus(), _cpage([node])]), settings_, window)
    assert out['commits_left_out'] == {}
    out = collect.collect(_FakeGH([_janus(), _cpage([node], total=2)]), settings_, window)
    assert out['commits_left_out'] == {PALEOS: 1}


def test_collect_main_lists_the_commits_and_the_cut(tmp_path, monkeypatch, capsys):
    """Each commit is printed with its id and date; the cut goes to the summary."""
    commits = [{'ref': 'PALEOS:c1', 'oid': _oid(1), 'committed_at': '2026-11-05T00:00:00Z'}]
    monkeypatch.setattr(collect, 'GitHub', lambda: 'gh')
    monkeypatch.setattr(
        collect,
        'collect',
        lambda gh, s, w: {
            'window': w,
            'prs': [],
            'releases': [],
            'commits': commits,
            'commits_left_out': {PALEOS: 3},
        },
    )
    out, summary = tmp_path / 'c.json', tmp_path / 's.md'
    args = ['--out', str(out), '--since', '2026-09-01', '--until', '2026-09-30']
    assert collect.main([*args, '--summary', str(summary)]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed.count(f'Commit PALEOS:c1 {_oid(1)} 2026-11-05T00:00:00Z') == 1
    assert summary.exists() and summary.read_text() == (
        f'<pre>\nCommits left out of {PALEOS}: 3\n</pre>\n'
    )


@pytest.mark.parametrize(
    ('change', 'message'),
    [
        ({'commits': ['PALEOS:c9']}, 'commit PALEOS:c9 is not in the collected set'),
        ({'section': 'design'}, 'a commit in section design'),
        ({'section': 'open'}, 'a commit in section open'),
        ({'commits': 'PALEOS:c1'}, 'field commits is missing or not a list'),
        ({'logins': ['bob']}, 'login bob is not an author of a cited item'),
        ({'text': 'Now 4 generators.'}, 'number 4 is in no cited source'),
        ({'commits': []}, 'cites no pull request, release or commit'),
        ({'section': 'data', 'commits': []}, 'cites no pull request, release or commit'),
    ],
)
def test_check_fails_closed_on_commits(change, message):
    """An unknown commit, a commit in design or open, and a wrong login or number fail."""
    fails = check.check(_cdata(), _draft(_centry(**change)))
    assert any(message in f for f in fails), fails


@pytest.mark.parametrize(
    ('field', 'ref', 'kind'),
    [
        ('prs', 'PROTEUS#1', 'PR'),
        ('releases', 'AGNI@9', 'release'),
        ('commits', 'PALEOS:c9', 'commit'),
        ('facts', 'F9', 'fact'),
    ],
)
def test_check_lists_an_unknown_citation_beside_known_ones(field, ref, kind):
    """An unknown citation next to known ones gives one failure line, and the other rules still run."""
    data = _cdata(releases=[_release()])
    entry = _centry(
        section='results',
        prs=['PROTEUS#849'],
        releases=['AGNI@1.13.0'],
        facts=['F1'],
        logins=['alice', 'bob', 'maraattia'],
    )
    assert check.check(data, _draft(entry)) == []
    entry[field] = [*entry[field], ref]
    entry['logins'] = [*entry['logins'], 'zed']
    try:
        out = check.check(data, _draft(entry))
    except Exception as err:
        out = [repr(err)]
    assert out == [
        f'entry "One consistency check": {kind} {ref} is not in the collected set',
        'entry "One consistency check": login zed is not an author of a cited item',
    ]


def test_check_accepts_a_commit_entry_with_its_numbers_and_facts():
    """A commit cites its own facts, its author and the numbers of its message."""
    data = _cdata(fact_list=[_fact(pr='PALEOS:c1')])
    entry = _centry(
        section='results', facts=['F1'], text='All 3 table generators share one check.'
    )
    assert check.check(data, _draft(entry)) == []


def test_a_window_with_only_commits_is_not_empty():
    """A commit is merged work, so a window with one is not a quiet week."""
    data = _cdata(prs=[_pr(status='open')], fact_list=[])
    assert not check.is_empty(data)
    assert check.check(data, _draft()) == [
        'the model returned no entries for a window that is not empty'
    ]
    quiet = _data(prs=[])
    body, _ = render.render_body(quiet, _draft(empty=True), False, 'r', [])
    assert (
        body.count(
            'Quiet week: no pull request was merged, no release was published and no commit '
            'was read between 1 and 29 September 2026 (UTC 2026-09-01T00:00:00Z to '
            '2026-09-30T00:00:00Z).'
        )
        == 1
    )
    data['commits'] = []
    assert check.is_empty(data)


def test_model_input_gives_each_commit_without_its_id_or_url():
    """The model gets the ref, title, body, author and size of a commit, no id and no URL."""
    got = draft.model_input(_cdata())
    c = _commit()
    assert got.get('commits') == [{k: c[k] for k in ('ref', 'title', 'body', 'author', 'size')}]
    assert _oid(1) not in json.dumps(got) and 'github.com' not in json.dumps(got)


def test_prompt_and_schema_name_the_commit_list():
    """The prompt gives the commit rules; the schema requires a list of commit refs."""
    prompt = (_ROOT / 'tools' / 'digest' / 'prompt.md').read_text()
    assert (
        prompt.count(
            'Commits are merged work in a repository without pull requests. Cite them by their '
            '`ref` (for example `PALEOS:c3`) in the list `commits`, only in `results`, '
            '`capabilities`, `install` or `data`, and group related commits into one entry.'
        )
        == 1
    )
    assert prompt.count('the authors of the cited pull requests, releases and commits') == 1
    assert (
        prompt.count(
            'the commits of the window to the default branch of repositories without pull '
            'requests (`commits`)'
        )
        == 1
    )
    assert prompt.count('`prs`, `releases`, `commits` and `facts`, never in `text`') == 1
    assert prompt.count('in the title or body of a cited pull request, release or commit') == 1
    item = json.loads((_ROOT / 'tools' / 'digest' / 'entry_schema.json').read_text())
    item = item['properties']['entries']['items']
    assert 'commits' in item['required']
    assert item['properties'].get('commits') == {'type': 'array', 'items': {'type': 'string'}}


def test_render_links_each_commit_with_its_short_id_and_author():
    """A commit links as the repository name and its 7-character id, with its author profile."""
    data = _cdata(fact_list=[_fact(pr='PALEOS:c1')])
    cap = _centry()
    res = _centry(section='results', facts=['F1'], title='Checked tables')
    try:
        body, _ = render.render_body(
            data, _draft(cap, res), True, 'https://run', _VALID['bots']
        )
    except Exception as err:
        body = repr(err)
    url = _commit()['url']
    link = f'[PALEOS {_oid(1)[:7]}]({url})'
    assert body.splitlines().count(f'{link}, by [maraattia](https://github.com/maraattia)') == 1
    row = next(line for line in body.splitlines() if line.startswith('| Checked tables |'))
    assert f'| 10 Sep | {link}, by ' in row
    urls = render.allowed_urls(data, 'https://run', _VALID['bots'])
    assert url in urls and 'https://github.com/maraattia' in urls
    assert render.scan_body(body, urls, []) == []
    assert body.count('releases and the commits of repositories without pull requests;') == 1


@pytest.mark.parametrize('n', [0, 1, 2])
def test_summary_counts_the_commits_of_a_repository_without_pull_requests(n):
    """The summary names the commits read, with the noun of their number, only when there are some."""
    data = _cdata()
    data['commits'] = [_commit(f'PALEOS:c{i + 1}') for i in range(n)]
    text = render.summary(data, 'https://run')
    noun = {1: '1 commit', 2: '2 commits'}.get(n)
    if noun:
        want = f'The digest also covers {noun} to the default branch of PALEOS, a repository without pull requests.'
        assert text.count(want) == 1, text
    else:
        assert 'commit' not in text


def test_attach_facts_reads_the_tracked_files_of_a_commit():
    """A commit that changes a tracked file gives facts against its parent, cited by its ref."""
    files = {
        (PALEOS, 'pyproject.toml', 'p1'): '[project]\ndependencies = ["numpy>=1"]\n',
        (PALEOS, 'pyproject.toml', _oid(1)): '[project]\ndependencies = ["numpy>=2"]\n',
    }
    data = {
        'prs': [],
        'commits': [
            _commit(files=['pyproject.toml']),
            _commit('PALEOS:c2', files=['a.py']),
            _commit('PALEOS:c3', files=['pyproject.toml'], parent_oid=None),
        ],
    }
    facts.attach_facts(_FakeGH(files=files), data, {'tracked': {}})
    assert [(f['id'], f['pr'], f['key'], f['new']) for f in data['facts']] == [
        ('F1', 'PALEOS:c1', 'dependencies:numpy', '>=2')
    ]


@pytest.mark.parametrize('bad', [[3], [None], [(PALEOS,)]])
def test_settings_refuse_a_commits_only_item_that_is_not_a_name(bad):
    """A commits_only item that is not a string fails the type rule, not only the repos rule."""
    try:
        common.validate_settings({**_VALID, 'commits_only': bad})
        err = None
    except common.DigestError as exc:
        err = str(exc)
    assert err == f'setting commits_only is missing or invalid: {bad!r}'


def test_collect_reads_every_commits_only_repository_and_cuts_long_titles():
    """Two commits-only repositories give the commits of both; a title is cut to 300 characters."""
    other = 'FormingWorlds/ZZ'
    settings_ = {
        **_VALID,
        'repos': [PALEOS, other],
        'commits_only': [PALEOS, other],
        'docs': {},
    }
    window = {'since': SINCE, 'until': UNTIL}
    pages = [
        _cpage([_cnode(_oid(1), SINCE, headline='y' * 400)]),
        _cpage([_cnode(_oid(2), SINCE)]),
    ]
    out = collect.collect(_FakeGH(pages), settings_, window)
    assert [c['ref'] for c in out['commits']] == ['PALEOS:c1', 'ZZ:c1']
    assert out['commits'][0]['title'] == 'y' * 300


def test_render_results_row_gives_the_first_date_of_its_items():
    """A results row that cites commits of two dates shows the earlier date."""
    data = _cdata()
    data['commits'].append(_commit('PALEOS:c2', committed_at='2026-09-20T00:00:00Z'))
    entry = _centry(section='results', commits=['PALEOS:c2', 'PALEOS:c1'], title='Two commits')
    body, _ = _render(_draft(entry), data)
    row = next(line for line in body.splitlines() if line.startswith('| Two commits |'))
    assert '| 10 Sep |' in row and '20 Sep' not in row


def test_render_links_docs_pages_only_in_capabilities_not_in_data():
    """A data entry of a pull request with docs pages gets no Docs line; a capability entry does."""
    page = {'path': 'How-to/p0', 'url': 'https://proteus-framework.org/PROTEUS/How-to/p0.html'}
    data = _data(prs=[_pr(docs=[page])], fact_list=[])
    for section, want in (('data', 0), ('capabilities', 1)):
        body, _ = _render(_draft(_entry(section=section, facts=[], title='D')), data)
        assert body.count('Docs: [How-to/p0]') == want, (section, body)


def test_render_disclaimer_asks_to_check_every_linked_item():
    """The disclaimer covers pull requests, releases and commits alike."""
    body, _ = _render(_draft(_entry()))
    assert body.count('check the linked items before you act on it.') == 1


@pytest.mark.parametrize(
    ('item', 'want'),
    [
        ({'author': 'dependabot', 'author_kind': 'Bot', 'oid': _oid(1)}, '`dependabot`'),
        ({'author': 'dependabot', 'author_kind': 'User', 'oid': _oid(1)}, '`dependabot`'),
        ({'author': '', 'author_kind': None}, 'unknown'),
        ({'author': None, 'author_kind': None, 'oid': _oid(1)}, 'unknown'),
    ],
)
def test_author_link_of_a_bot_commit_or_an_empty_login(item, want):
    """A bot that authored a commit is a code span; an empty or missing login is unknown."""
    assert render.author_link(item, ['dependabot']) == want


def _not_read(n, more='more '):
    verb = 'is' if n == 1 else 'are'
    noun = f'{n} {more}commit{"" if n == 1 else "s"}'
    return f'{noun} of PALEOS in the window {verb} not read, merge commits included.'


@pytest.mark.parametrize('left', [1, 50])
def test_summary_names_the_commits_over_the_cap(left):
    """Commits of the window over max_commits are counted in the post, once per repository."""
    settings_ = {**_VALID, 'repos': [PALEOS], 'commits_only': [PALEOS], 'max_commits': 100}
    nodes = [_cnode(_oid(i), SINCE) for i in range(1, 101)]
    out = collect.collect(
        _FakeGH([_cpage(nodes, total=100 + left)]), settings_, {'since': SINCE, 'until': UNTIL}
    )
    assert out['commits_left_out'] == {PALEOS: left}
    text = render.summary(out, 'https://run')
    want = (
        'The digest also covers 100 commits to the default branch of PALEOS, a repository '
        f'without pull requests. {_not_read(left)}'
    )
    assert text.count(want) == 1, text


def test_summary_without_a_cut_names_no_commit_over_the_cap():
    """A repository with every commit read gets no sentence on commits not read."""
    assert 'not read' not in render.summary(_cdata(), 'https://run')


def test_quiet_week_names_the_commits_over_the_cap():
    """A window whose only commits were over the cap says so and does not say that none was read."""
    data = _data(prs=[], fact_list=[])
    data['repos'] = [*data['repos'], PALEOS]
    data['commits'], data['commits_left_out'] = [], {PALEOS: 3}
    assert check.is_empty(data)
    body, _ = render.render_body(data, _draft(empty=True), False, 'r', [])
    assert body.count(_not_read(3)) == 1 and body.count(_not_read(3, '')) == 1, body
    assert 'no commit was read' not in body
    assert (
        body.count(
            'Quiet week: no pull request was merged, no release was published and no commit '
            'was kept between 1 and 29 September 2026'
        )
        == 1
    )


def test_scan_body_refuses_a_commit_link_that_was_not_collected():
    """A link to an uncollected commit of PALEOS or to a commit of another repository fails."""
    urls = render.allowed_urls(_cdata(), 'https://run', [])
    other = f'https://github.com/{PALEOS}/commit/{_oid(7)}'
    foreign = f'https://github.com/FormingWorlds/PROTEUS/commit/{_oid(1)}'
    body = f'[a]({_commit()["url"]}) [b]({other}) [c]({foreign})'
    assert render.scan_body(body, urls, []) == [f'a link to {other}', f'a link to {foreign}']


def test_publish_refuses_a_body_with_a_tampered_commit_link(tmp_path, monkeypatch):
    """Publish scans the final body, so a commit link swapped for another commit is never posted."""
    url = _commit()['url']
    code, posted = _publish(tmp_path, monkeypatch, None, _MON, commits=True)
    assert code == 0 and len(posted) == 1
    assert (tmp_path / 'out' / 'digest.md').read_text().count(url) == 1
    with pytest.raises(common.DigestError, match=r'^not deposited: 1 link problems$'):
        _publish(tmp_path, monkeypatch, None, _MON, commits=True, tamper=(url, url[:-1] + '1'))


def test_collect_commits_reads_every_tracked_file_when_the_file_list_is_missing(capsys):
    """A commit whose file list GitHub does not give is marked as cut and named in the run log."""
    gh = _FakeGH([_cpage([_cnode(_oid(1), SINCE)])], commit_files={_oid(1): None})
    commits, _, _ = collect.collect_commits(gh, PALEOS, {'since': SINCE, 'until': UNTIL}, 9)
    assert (commits[0]['files'], commits[0]['files_truncated']) == ([], True)
    printed = capsys.readouterr().out.splitlines()
    assert (
        printed.count(
            f'Commit PALEOS:c1 {_oid(1)}: no file list from GitHub; facts read every tracked file'
        )
        == 1
    )


def test_attach_facts_reads_a_tracked_file_of_a_commit_without_a_file_list():
    """A cut file list makes the facts step read every tracked file of the commit."""
    files = {
        (PALEOS, 'pyproject.toml', 'p1'): '[project]\ndependencies = ["numpy>=1"]\n',
        (PALEOS, 'pyproject.toml', _oid(1)): '[project]\ndependencies = ["numpy>=2"]\n',
    }
    data = {'prs': [], 'commits': [_commit(files=[], files_truncated=True)]}
    facts.attach_facts(_FakeGH(files=files), data, {'tracked': {}})
    assert [(f['pr'], f['key'], f['new']) for f in data['facts']] == [
        ('PALEOS:c1', 'dependencies:numpy', '>=2')
    ]


FWL = 'FormingWorlds/fwl-io'
MANIFEST = 'src/fwl_io/data/shared_manifest.toml'
REGISTRY = 'src/fwl_io/data/interior.eos.paleos_iron.registry.txt'
_MAN_OLD = """[meta]
version = 3

[interior.eos.paleos_iron]
name = "PALEOS iron equation of state"
zenodo = "10.5281/zenodo.1"
dataverse = "10.34894/A"
files = ["iron.dat"]
required_by = ["zalmoxis"]

[interior.eos.seager_2007]
name = "Seager"
zenodo = "10.5281/zenodo.7"
"""


def _man(**over):
    text = _MAN_OLD
    for old, new in over.items():
        text = text.replace(old, new)
    return text


def test_settings_track_both_manifests_and_the_paleos_registries():
    """Every dataset of both manifests and the file sums of the 4 PALEOS datasets are tracked."""
    reg = [
        f'src/fwl_io/data/interior.eos.paleos_{n}.registry.txt'
        for n in ('iron', 'mgsio3', 'mgsio3_unified', 'h2o')
    ]
    assert _VALID['tracked'][FWL] == [MANIFEST, *reg]
    assert (
        'src/proteus/data/proteus_manifest.toml' in _VALID['tracked']['FormingWorlds/PROTEUS']
    )


def test_manifest_map_keeps_the_source_fields_of_each_dataset():
    """A dataset is a table with a zenodo DOI; its name and users are not compared."""
    assert facts.manifest_map(_MAN_OLD) == {
        'interior.eos.paleos_iron': {
            'zenodo': '10.5281/zenodo.1',
            'dataverse': '10.34894/A',
            'files': ['iron.dat'],
        },
        'interior.eos.seager_2007': {'zenodo': '10.5281/zenodo.7'},
    }
    assert facts.manifest_map(None) == {}


def test_registry_map_reads_one_sum_per_file():
    """Each line names a file and its sum; blank and comment lines are skipped."""
    text = '# sums\n\n  # indented\niron.dat md5:aa\nwater.dat md5:bb\n'
    try:
        got = facts.registry_map(text, REGISTRY)
    except ValueError as err:
        got = repr(err)
    assert got == {
        'interior.eos.paleos_iron:iron.dat': {'value': 'md5:aa'},
        'interior.eos.paleos_iron:water.dat': {'value': 'md5:bb'},
    }
    assert facts.registry_map(None, REGISTRY) == {}


@pytest.mark.parametrize(
    'line', ['iron.dat', 'iron.dat md5:aa extra', 'iron.dat aa', 'iron.dat md5aa']
)
def test_registry_map_refuses_a_line_that_is_not_a_file_and_a_sum(line):
    """A malformed registry line is an unreadable file, not a silent empty map."""
    with pytest.raises(ValueError, match='registry line'):
        facts.registry_map(line + '\n', REGISTRY)


@settings(max_examples=300, deadline=None)
@given(st.text(alphabet=' \tabc.:#5\n', max_size=40))
def test_registry_map_gives_a_map_or_a_value_error(text):
    """Any text gives a map of the registry stem or a ValueError, nothing else."""
    try:
        out = facts.registry_map(text, REGISTRY)
    except ValueError:
        return
    assert all(k.startswith('interior.eos.paleos_iron:') for k in out)
    assert all(v['value'].startswith('md5:') for v in out.values())


@pytest.mark.parametrize(
    ('new', 'want'),
    [
        (
            _man(**{'zenodo.1"': 'zenodo.2"'}),
            [
                (
                    'dataset',
                    'zenodo',
                    'interior.eos.paleos_iron',
                    '10.5281/zenodo.1',
                    '10.5281/zenodo.2',
                )
            ],
        ),
        (
            _man(**{'34894/A': '34894/B'}),
            [('dataset', 'dataverse', 'interior.eos.paleos_iron', '10.34894/A', '10.34894/B')],
        ),
        (
            _man(**{'["iron.dat"]': '["iron2.dat"]'}),
            [('dataset', 'files', 'interior.eos.paleos_iron', ['iron.dat'], ['iron2.dat'])],
        ),
        (_man(**{'"Seager"': '"Seager et al."', 'version = 3': 'version = 4'}), []),
        (
            _MAN_OLD + '\n[interior.eos.new]\nzenodo = "10.5281/zenodo.9"\n',
            [('dataset list', 'added', 'interior.eos.new', None, None)],
        ),
        (
            _MAN_OLD.split('[interior.eos.seager_2007]')[0],
            [('dataset list', 'removed', 'interior.eos.seager_2007', None, None)],
        ),
        (
            _man(**{'34894/A': '34894/B', 'zenodo.1"': 'zenodo.2"'}),
            [
                (
                    'dataset',
                    'zenodo',
                    'interior.eos.paleos_iron',
                    '10.5281/zenodo.1',
                    '10.5281/zenodo.2',
                ),
                (
                    'dataset',
                    'dataverse',
                    'interior.eos.paleos_iron',
                    '10.34894/A',
                    '10.34894/B',
                ),
            ],
        ),
    ],
    ids=['zenodo', 'dataverse', 'files', 'name-and-meta', 'added', 'removed', 'two-fields'],
)
def test_diff_file_gives_dataset_facts_from_a_manifest(new, want):
    """A changed source of a dataset is a dataset fact; an added or removed dataset is a list fact."""
    got = facts.diff_file(MANIFEST, _MAN_OLD, new)
    assert [(f['kind'], f['change'], f['key'], f['old'], f['new']) for f in got] == want
    assert all(f['file'] == MANIFEST for f in got)


def test_diff_file_gives_dataset_file_facts_from_a_registry():
    """A changed sum is a dataset file fact; a file added to a registry is a list fact."""
    got = facts.diff_file(REGISTRY, 'iron.dat md5:aa\n', 'iron.dat md5:bb\nnew.dat md5:cc\n')
    assert [(f['kind'], f['change'], f['key'], f['old'], f['new']) for f in got] == [
        ('dataset file', 'value', 'interior.eos.paleos_iron:iron.dat', 'md5:aa', 'md5:bb'),
        ('dataset list', 'added', 'interior.eos.paleos_iron:new.dat', None, 'md5:cc'),
    ]


def test_known_keys_name_the_datasets_of_a_manifest():
    """The key check knows each dataset by its manifest key, not by its name or users."""
    gh = _FakeGH(
        files={(FWL, MANIFEST, None): _MAN_OLD, (FWL, REGISTRY, None): 'iron.dat md5:aa\n'}
    )
    keys = facts.known_keys(gh, {'tracked': {FWL: [MANIFEST, REGISTRY]}}, [])
    assert keys == {
        'interior.eos.paleos_iron',
        'interior.eos.seager_2007',
        'interior.eos.paleos_iron:iron.dat',
    }


def test_attach_facts_reads_a_new_paleos_version_from_an_fwl_io_pull_request():
    """An fwl-io pull request that changes the PALEOS DOI gives a dataset fact cited by its ref."""
    pr = _pr('fwl-io#90', files=[MANIFEST])
    files = {
        (FWL, MANIFEST, 'p1'): _MAN_OLD,
        (FWL, MANIFEST, 'm1'): _man(**{'zenodo.1"': 'zenodo.2"'}),
        (FWL, MANIFEST, None): _man(**{'zenodo.1"': 'zenodo.2"'}),
    }
    data = {'prs': [pr]}
    facts.attach_facts(_FakeGH(files=files), data, {'tracked': {FWL: [MANIFEST]}})
    assert [(f['id'], f['pr'], f['kind'], f['key']) for f in data['facts']] == [
        ('F1', 'fwl-io#90', 'dataset', 'interior.eos.paleos_iron')
    ]


def _dataset_case(kind, change):
    fact = {
        **_fact(pr='fwl-io#90', key='interior.eos.paleos_iron'),
        'file': MANIFEST,
        'kind': kind,
        'change': change,
        'old': '10.5281/zenodo.1' if change == 'zenodo' else None,
        'new': '10.5281/zenodo.2' if change == 'zenodo' else None,
    }
    data = _data(prs=[_pr('fwl-io#90')], fact_list=[fact])
    data['repos'] = [*data['repos'], FWL]
    entry = _entry(
        prs=['fwl-io#90'], title='New PALEOS tables', text='The iron tables are new.'
    )
    return data, entry


def test_check_takes_a_changed_dataset_in_results_but_not_an_added_one():
    """A new version of a dataset changes results; a dataset that is only added does not."""
    data, entry = _dataset_case('dataset', 'zenodo')
    assert check.check(data, _draft(entry)) == []
    data, entry = _dataset_case('dataset list', 'added')
    fails = check.check(data, _draft(entry))
    assert any('a results entry cites no fact or release' in f for f in fails), fails
    entry['section'] = 'data'
    assert check.check(data, _draft(entry)) == []


def test_render_prints_a_dataset_fact_with_its_field():
    """A dataset fact reads as the dataset, the field and the old and new value."""
    data, entry = _dataset_case('dataset', 'zenodo')
    body, _ = _render(_draft(entry), data)
    assert '`interior.eos.paleos_iron` zenodo: `10.5281/zenodo.1` → `10.5281/zenodo.2`' in body


def test_prompt_puts_a_changed_dataset_in_results_and_an_added_one_not():
    """The prompt says which dataset facts change results."""
    prompt = (_ROOT / 'tools' / 'digest' / 'prompt.md').read_text()
    want = (
        'A fact of kind `dataset` or `dataset file` is a new version of a data table that runs '
        'download, so it changes results. A fact of kind `dataset list` (a dataset or a file '
        'added or removed) does not, and it cannot be the only fact of a `results` entry.'
    )
    assert prompt.count(want) == 1


@pytest.mark.parametrize(
    ('path', 'kind'),
    [
        ('docs/Reference/config/config_schema.json', 'config'),
        ('docs/Reference/output_schema.json', 'output column'),
        ('pyproject.toml', 'dependency'),
        ('Project.toml', 'dependency'),
        ('manifest.toml', 'dataset'),
        (MANIFEST, 'dataset'),
        (REGISTRY, 'dataset file'),
        ('input/default.toml', 'config'),
        ('docs/notes.txt', 'config'),
    ],
)
def test_parser_picks_the_fact_kind_by_path(path, kind):
    """The path of a tracked file sets the kind of its facts."""
    assert facts.parser(path)[0] == kind


def test_an_added_key_outside_a_manifest_keeps_its_kind():
    """Only a dataset or registry file that is added or removed is a dataset list fact."""
    got = facts.diff_file('input/default.toml', '[a]\nx = 1\n', '[a]\nx = 1\ny = 2\n')
    assert [(f['kind'], f['change'], f['key']) for f in got] == [('config', 'added', 'a.y')]
    old, new = '[project]\ndependencies = []\n', '[project]\ndependencies = ["numpy>=2"]\n'
    got = facts.diff_file('pyproject.toml', old, new)
    assert [(f['kind'], f['change']) for f in got] == [('dependency', 'added')]


def test_github_commit_files_without_a_files_key_gives_an_empty_list(monkeypatch):
    """A REST answer with no files key is a commit with no changed files, not a missing commit."""
    monkeypatch.setattr(common.GitHub, '_request', lambda *a, **k: b'{}')
    assert common.GitHub('t').commit_files(PALEOS, 'abc') == []


def test_commit_record_reads_a_null_message_body_as_empty():
    """A commit whose message body is null gets an empty raw body."""
    node = _cnode(_oid(1), SINCE)
    node['messageBody'] = None
    assert collect.commit_record(PALEOS, node, SINCE, UNTIL)['raw_body'] == ''


def test_a_window_with_an_open_then_a_merged_pull_request_is_not_empty():
    """Any merged pull request makes the window not empty, whatever its place in the list."""
    data = _data(prs=[_pr('PROTEUS#900', status='open'), _pr()], fact_list=[])
    assert not check.is_empty(data)


def test_schema_sections_are_the_sections_of_the_post():
    """The model can return an entry for every section of the post, and for no other."""
    schema = json.loads((_ROOT / 'tools' / 'digest' / 'entry_schema.json').read_text())
    enum = schema['properties']['entries']['items']['properties']['section']['enum']
    assert enum == ['results', 'capabilities', 'install', 'data', 'design', 'open']
    assert enum == list(common.SECTIONS)


def test_settings_refuse_a_docs_site_that_is_not_text():
    """A docs site given as a number fails the docs rule with a settings error."""
    try:
        common.validate_settings({**_VALID, 'docs': {'FormingWorlds/PROTEUS': 3}})
        err = None
    except Exception as exc:
        err = exc
    assert isinstance(err, common.DigestError), repr(err)
    assert 'setting docs is missing or invalid' in str(err)


# Artifact-only publication

HOME = 'FormingWorlds/PROTEUS'
_ARTS = (
    f'https://api.github.com/repos/{HOME}/actions/artifacts?name=digest-live&per_page=100&page='
)


def _run(**over):
    return {
        'path': '.github/workflows/weekly-digest.yml',
        'event': 'schedule',
        'head_branch': 'main',
        'head_repository': {'full_name': HOME},
        'conclusion': 'success',
        'updated_at': '2027-06-01T00:00:00Z',
        **over,
    }


def _art(i, expired=False, **run):
    wr = {'id': 100 + i, 'head_branch': 'main', 'head_repository_id': 1, 'repository_id': 1}
    return {'id': i, 'expired': expired, 'workflow_run': {**wr, **run}}


def _doc(until='2026-11-30T22:23:00Z', **over):
    return {
        'live': True,
        'run_id': '7',
        'run_url': f'https://github.com/{HOME}/actions/runs/7',
        'event': 'schedule',
        'since': '2026-11-24T06:09:28Z',
        'until': until,
        'title': 'PROTEUS weekly digest, 1 December 2026',
        'body': 'B',
        **over,
    }


def _live_gh(arts, runs, docs, pages=1):
    rest = {f'{_ARTS}{p}': {'artifacts': arts if p == 1 else []} for p in range(1, pages + 2)}
    rest.update(
        {
            f'https://api.github.com/repos/{HOME}/actions/runs/{100 + i}': r
            for i, r in runs.items()
        }
    )
    return _FakeGH(rest=rest, zips={(i, 'digest.json'): d for i, d in docs.items()})


@pytest.mark.parametrize(
    'over',
    [
        {'path': '.github/workflows/other.yml'},
        {'event': 'pull_request'},
        {'event': 'push'},
        {'head_branch': 'tl/x'},
        {'head_repository': {'full_name': 'fork/PROTEUS'}},
        {'head_repository': None},
        {'conclusion': 'failure'},
        {'conclusion': None},
    ],
)
def test_trusted_run_needs_our_scheduled_or_dispatched_run_on_main(over):
    """Only a finished run of the digest workflow on main of this repository counts."""
    assert collect.trusted_run(_run(), HOME)
    assert not collect.trusted_run(_run(**over), HOME)
    try:
        none = collect.trusted_run(None, HOME)
    except Exception as err:
        none = repr(err)
    assert none is False


def test_trusted_run_takes_a_manual_run():
    """A manual run on main counts; its artifact exists only when it was live."""
    assert collect.trusted_run(_run(event='workflow_dispatch'), HOME)


@pytest.mark.parametrize(
    ('doc', 'ok'),
    [
        (_doc(), True),
        (_doc(live=False), False),
        (_doc(live='true'), False),
        (_doc(until='never'), False),
        (_doc(until=None), False),
        ({k: v for k, v in _doc().items() if k != 'until'}, False),
        (None, False),
        ([], False),
    ],
)
def test_live_doc_state_reads_only_a_live_digest_with_a_valid_end(doc, ok):
    """The window end comes from a live digest.json with a parseable until."""
    try:
        got = collect.live_doc_state(doc, '2027-06-01T00:00:00Z')
    except Exception as err:
        got = repr(err)
    if ok:
        assert got == {
            'until': '2026-11-30T22:23:00Z',
            'run_id': '7',
            'title': 'PROTEUS weekly digest, 1 December 2026',
            'url': f'https://github.com/{HOME}/actions/runs/7',
        }
    else:
        assert got is None


def test_live_state_takes_the_newest_trusted_live_artifact():
    """An expired artifact, an untrusted run and a dry document are passed over."""
    arts = [_art(1, expired=True), _art(2), _art(3), _art(4)]
    runs = {2: _run(event='pull_request'), 3: _run(), 4: _run()}
    docs = {
        1: _doc('2026-12-30T00:00:00Z'),
        2: _doc('2026-12-20T00:00:00Z'),
        3: _doc(live=False),
        4: _doc(),
    }
    gh = _live_gh(arts, runs, docs)
    assert (collect.live_state(gh, HOME) or {}).get('until') == '2026-11-30T22:23:00Z'
    assert f'https://api.github.com/repos/{HOME}/actions/runs/101' not in gh.got


def test_live_state_reads_the_next_page_and_stops_at_the_end():
    """A page without a trusted artifact leads to the next page; an empty page ends the search."""
    rest = {
        f'{_ARTS}1': {'artifacts': [_art(2)]},
        f'{_ARTS}2': {'artifacts': [_art(4)]},
        f'https://api.github.com/repos/{HOME}/actions/runs/102': _run(head_branch='x'),
        f'https://api.github.com/repos/{HOME}/actions/runs/104': _run(),
    }
    rest[f'{_ARTS}3'] = {'artifacts': []}
    rest[f'{_ARTS}4'] = {'artifacts': [_art(6)]}
    gh = _FakeGH(
        rest=rest,
        zips={(4, 'digest.json'): _doc(), (6, 'digest.json'): _doc('2027-01-01T00:00:00Z')},
    )
    assert (collect.live_state(gh, HOME) or {}).get('until') == '2026-11-30T22:23:00Z'
    assert [u for u in gh.got if '?name=' in u] == [f'{_ARTS}1', f'{_ARTS}2', f'{_ARTS}3']
    gh = _FakeGH(rest={f'{_ARTS}1': {'artifacts': []}})
    assert collect.live_state(gh, HOME) is None
    with pytest.raises(common.DigestError, match=f'^{re.escape(_ARTS)}1 answered 404$'):
        collect.live_state(_FakeGH(), HOME)


def test_window_state_falls_back_to_the_last_post_while_no_live_digest_exists(monkeypatch):
    """The first artifact-only window starts at the marker of discussion 1121."""
    now = datetime(2026, 11, 30, 22, 23, tzinfo=timezone.utc)
    marker = {
        'until': '2026-11-24T06:09:28Z',
        'url': 'https://github.com/FormingWorlds/PROTEUS/discussions/1121',
    }
    monkeypatch.setattr(collect, 'live_state', lambda gh, home: None)
    monkeypatch.setattr(collect, 'previous_state', lambda gh, home, cat: marker)
    state = collect.window_state('gh', HOME, 'weekly-digest', now)
    assert state == marker
    assert collect.resolve_window(None, None, state, now)['since'] == '2026-11-24T06:09:28Z'
    monkeypatch.setattr(
        collect, 'live_state', lambda gh, home: {'until': '2026-11-30T22:23:00Z'}
    )
    monkeypatch.setattr(collect, 'previous_state', lambda *a: pytest.fail('post read'))
    assert collect.window_state('gh', HOME, 'weekly-digest', now) == {
        'until': '2026-11-30T22:23:00Z'
    }


@pytest.mark.parametrize(('days', 'kept'), [(35, True), (36, False)])
def test_window_state_drops_a_fallback_older_than_35_days(monkeypatch, capsys, days, kept):
    """A post marker more than 35 days old gives the 7-day window and a notice."""
    now = datetime(2027, 3, 1, tzinfo=timezone.utc)
    until = common.iso(now - timedelta(days=days))
    monkeypatch.setattr(collect, 'live_state', lambda gh, home: None)
    monkeypatch.setattr(collect, 'previous_state', lambda *a: {'until': until})
    state = collect.window_state('gh', HOME, 'weekly-digest', now)
    assert (state == {'until': until}) is kept
    assert ('::notice::' in capsys.readouterr().out) is not kept


def test_window_state_keeps_an_old_live_digest(monkeypatch, capsys):
    """The 35-day limit applies to the post fallback only, not to a live digest."""
    now = datetime(2027, 3, 1, tzinfo=timezone.utc)
    old = {'until': '2026-12-01T00:00:00Z'}
    monkeypatch.setattr(collect, 'live_state', lambda gh, home: old)
    monkeypatch.setattr(collect, 'previous_state', lambda *a: {'until': '2027-02-28T00:00:00Z'})
    assert collect.window_state('gh', HOME, 'weekly-digest', now) == old
    assert '::notice::' not in capsys.readouterr().out


def test_github_reads_json_and_one_file_of_an_artifact(monkeypatch):
    """A REST answer is JSON; an artifact zip gives one member, and a missing one gives None."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as z:
        z.writestr('digest.md', 'B')
        z.writestr('digest.json', json.dumps({'live': True}))
    answers = {'https://api.github.com/x': b'{"a": 1}', 'https://z/1': buf.getvalue()}
    seen = []

    def fake(self, url, **k):
        seen.append(k)
        return answers.get(url)

    monkeypatch.setattr(common.GitHub, '_request', fake)
    gh = common.GitHub('t')
    assert gh.get_json('https://api.github.com/x') == {'a': 1}
    assert gh.get_json('https://api.github.com/none') is None
    assert seen == [{}, {}], 'a REST read keeps its retries'
    art = {'archive_download_url': 'https://z/1', 'url': 'https://api.github.com/none'}
    try:
        got = gh.artifact_json(art, 'digest.json')
    except ValueError as err:
        got = repr(err)
    assert got == {'live': True}
    assert gh.artifact_json(art, 'other.json') is None
    with pytest.raises(common.DigestError, match='^artifact https://z/9 answered 404$'):
        gh.artifact_json({'archive_download_url': 'https://z/9'}, 'digest.json')


def test_deposit_writes_the_live_digest_for_the_copy_workflow(tmp_path, monkeypatch):
    """A live run writes digest.json with the fields the copy needs and digest.md with the body."""
    url = f'https://github.com/{HOME}/actions/runs/9'
    rc, posted = _publish(tmp_path, monkeypatch, None, _MON, run_url=url)
    assert rc == 0 and posted == ['PROTEUS weekly digest, 24 November 2026']
    doc = json.loads((tmp_path / 'live' / 'digest.json').read_text())
    body = json.loads((tmp_path / 'out' / 'digest.json').read_text())['body']
    assert doc == {
        'live': True,
        'run_id': '9',
        'run_url': url,
        'event': 'schedule',
        'since': SINCE,
        'until': _MON,
        'title': 'PROTEUS weekly digest, 24 November 2026',
        'body': body,
    }
    assert (tmp_path / 'live' / 'digest.md').read_text() == body
    assert '@' not in body and '](https://github.com/alice)' in body
    assert (tmp_path / 'gh_output').read_text() == 'deposited=true\n'


def test_deposit_refuses_a_run_off_the_default_branch(tmp_path, monkeypatch):
    """A run on another branch never deposits a live digest, even with post ticked."""
    with pytest.raises(common.DigestError, match='^not deposited: not on the default branch$'):
        _publish(tmp_path, monkeypatch, None, _MON, ref='refs/heads/tl/x')
    assert not (tmp_path / 'live').exists()


def test_deposit_skips_a_second_digest_for_the_same_meeting(tmp_path, monkeypatch, capsys):
    """A live digest with the same title as the newest one deposits nothing and says why."""
    last = _last('2026-11-20T10:00:00Z', '8', 'PROTEUS weekly digest, 24 November 2026')
    last['url'] = 'https://github.com/x/actions/runs/8'
    rc, posted = _publish(tmp_path, monkeypatch, last, _MON, '9')
    assert rc == 0 and posted == []
    out = capsys.readouterr().out
    assert 'the newest live digest of run 8 has the same title' in out
    assert last['url'] not in out
    assert (tmp_path / 'gh_output').read_text() == 'deposited=false\n'


def test_post_has_no_discussion_writer():
    """The digest is published only as an artifact."""
    assert not hasattr(post, 'create_discussion')
    assert 'createDiscussion' not in (_ROOT / 'tools' / 'digest' / 'post.py').read_text()


def test_workflow_uploads_the_live_digest_last_and_keeps_it_90_days():
    """The live artifact is uploaded only after a deposit, as the last step, for 90 days."""
    _, jobs = _jobs()
    steps = jobs['publish'].split('      - ')
    last = steps[-1]
    assert 'uses: actions/upload-artifact@v6' in last
    assert f'          name: {collect.LIVE_ARTIFACT}\n' in last
    assert "if: steps.deposit.outputs.deposited == 'true'" in last
    assert 'retention-days: 90' in last and 'path: live/' in last
    deposit = steps[-2]
    assert 'id: deposit' in deposit and 'post.py deposit' in deposit
    assert '--live-dir live --output "$GITHUB_OUTPUT"' in deposit


def test_deposit_skips_every_rerun(tmp_path, monkeypatch, capsys):
    """A rerun (attempt 2 or later) deposits nothing; GitHub deletes the artifacts of attempt 1."""
    for attempt, deposited in (('2', False), ('3', False), ('1', True)):
        rc, posted = _publish(tmp_path, monkeypatch, None, _MON, attempt=attempt)
        assert rc == 0 and bool(posted) is deposited, attempt
        assert (
            (tmp_path / 'gh_output')
            .read_text()
            .endswith(f'deposited={str(deposited).lower()}\n')
        )
        out = capsys.readouterr().out
        assert ('a rerun' in out) is not deposited, out


def test_live_state_takes_the_latest_window_end_not_the_list_order():
    """GitHub lists artifacts by id, not by time, so the latest window end wins."""
    arts = [_art(2), _art(3)]
    runs = {2: _run(), 3: _run()}
    docs = {2: _doc('2026-11-30T22:23:00Z'), 3: _doc('2026-12-07T22:23:00Z', run_id='8')}
    assert collect.live_state(_live_gh(arts, runs, docs), HOME)['run_id'] == '8'


def test_live_state_keeps_the_latest_end_when_it_comes_first():
    """A newer live digest listed before an older one keeps the window from moving back."""
    arts = [_art(3), _art(2)]
    runs = {2: _run(), 3: _run()}
    docs = {3: _doc('2026-12-07T22:23:00Z', run_id='8'), 2: _doc('2026-11-30T22:23:00Z')}
    assert (collect.live_state(_live_gh(arts, runs, docs), HOME) or {}).get('run_id') == '8'


def test_collect_main_starts_the_window_at_the_state(tmp_path, monkeypatch):
    """Without a window the run starts at the window state, not at the last 7 days."""
    monkeypatch.setattr(collect, 'GitHub', lambda: 'gh')
    monkeypatch.setattr(collect, 'window_state', lambda *a: {'until': '2026-11-24T06:09:28Z'})
    monkeypatch.setattr(collect, 'previous_state', lambda *a: {'until': '2020-01-01T00:00:00Z'})
    monkeypatch.setattr(
        collect, 'collect', lambda gh, s, w: {'window': w, 'prs': [], 'releases': []}
    )
    out = tmp_path / 'c.json'
    assert collect.main(['--out', str(out)]) == 0
    window = json.loads(out.read_text())['window']
    assert window['since'] == '2026-11-24T06:09:28Z' and window['backdated'] is False


def test_deposit_records_the_event_and_keeps_earlier_output_lines(tmp_path, monkeypatch):
    """A manual live run writes its event, and the output file keeps the lines before it."""
    (tmp_path / 'live').mkdir()
    (tmp_path / 'gh_output').write_text('live=true\n')
    try:
        rc, posted = _publish(
            tmp_path,
            monkeypatch,
            None,
            _MON,
            event='workflow_dispatch',
            post_input='true',
            keep_output=True,
        )
    except OSError as err:
        rc, posted = repr(err), []
    assert rc == 0 and posted
    doc = json.loads((tmp_path / 'live' / 'digest.json').read_text())
    assert doc['event'] == 'workflow_dispatch'
    assert (tmp_path / 'gh_output').read_text() == 'live=true\ndeposited=true\n'


@pytest.mark.parametrize(
    ('name', 'deposited'), [('GITHUB_REF', False), ('GITHUB_RUN_ATTEMPT', True)]
)
def test_deposit_without_a_runner_variable(tmp_path, monkeypatch, name, deposited):
    """No branch name refuses the deposit; no attempt number counts as a first attempt."""
    try:
        rc, posted = _publish(tmp_path, monkeypatch, None, _MON, unset=name)
        got = bool(posted)
    except common.DigestError as err:
        got = str(err)
    if deposited:
        assert got is True
    else:
        assert got == 'not deposited: not on the default branch'


# Final check, return 2


def test_live_state_skips_an_artifact_off_main_before_the_run_lookup():
    """The list answer already names the branch and the head repository, so no run is read."""
    arts = [_art(2, head_branch='tl/x'), _art(3, head_repository_id=9), _art(4)]
    runs = {2: _run(), 3: _run(), 4: _run()}
    docs = {2: _doc('2027-01-01T00:00:00Z'), 3: _doc('2027-01-01T00:00:00Z'), 4: _doc()}
    gh = _live_gh(arts, runs, docs)
    assert (collect.live_state(gh, HOME) or {}).get('until') == '2026-11-30T22:23:00Z'
    assert [u.rsplit('/', 1)[1] for u in gh.got if '/runs/' in u] == ['104']


@pytest.mark.parametrize(('last', 'fails'), [(100, True), (99, False)])
def test_live_state_fails_when_the_page_limit_leaves_artifacts_unread(monkeypatch, last, fails):
    """A full last page means more artifacts than the search reads: an error, not a silent miss."""
    monkeypatch.setattr(collect, 'ARTIFACT_PAGES', 2)
    other = [_art(i, head_branch='x') for i in range(100)]
    rest = {f'{_ARTS}1': {'artifacts': other}, f'{_ARTS}2': {'artifacts': other[:last]}}
    gh = _FakeGH(rest=rest)
    try:
        got = collect.live_state(gh, HOME)
    except common.DigestError as err:
        got = str(err)
    want = 'more than 200 digest-live artifacts; the newest trusted one can be unread'
    assert got == (want if fails else None)


def test_live_state_refuses_a_window_end_after_its_run_ended():
    """A digest.json whose until is later than its run's last update is not a window end."""
    arts = [_art(2), _art(3)]
    runs = {2: _run(updated_at='2026-12-01T00:00:00Z'), 3: _run()}
    docs = {2: _doc('2026-12-01T00:00:01Z'), 3: _doc()}
    assert (collect.live_state(_live_gh(arts, runs, docs), HOME) or {}).get(
        'until'
    ) == '2026-11-30T22:23:00Z'
    runs[2] = _run(updated_at='2026-12-01T00:00:01Z')
    assert (collect.live_state(_live_gh(arts, runs, docs), HOME) or {}).get(
        'until'
    ) == '2026-12-01T00:00:01Z'
    assert collect.live_doc_state(_doc(), None) is None


def test_live_state_fails_on_a_404_for_the_zip_of_a_trusted_run():
    """A trusted candidate whose zip is gone stops the run instead of moving the window back."""
    gh = _live_gh([_art(2)], {2: _run()}, {})
    gh.artifact_json = lambda art, member: (_ for _ in ()).throw(
        common.DigestError('artifact https://z/2 answered 404')
    )
    with pytest.raises(common.DigestError, match='answered 404'):
        collect.live_state(gh, HOME)


def test_collect_main_warns_when_no_earlier_digest_is_found(tmp_path, monkeypatch, capsys):
    """With no live digest and no usable marker the window is 7 days, and the run says so."""
    monkeypatch.setattr(collect, 'GitHub', lambda: 'gh')
    monkeypatch.setattr(collect, 'window_state', lambda *a: None)
    monkeypatch.setattr(
        collect, 'collect', lambda gh, s, w: {'window': w, 'prs': [], 'releases': []}
    )
    out = tmp_path / 'c.json'
    assert collect.main(['--out', str(out)]) == 0
    window = json.loads(out.read_text())['window']
    assert window.get('no_earlier') is True and window['backdated'] is False
    want = '::warning::No earlier digest was found; the window is the last 7 days'
    assert capsys.readouterr().out.splitlines().count(want) == 1
    assert collect.main(['--out', str(out), '--until', '2026-11-01']) == 0
    assert 'no_earlier' not in json.loads(out.read_text())['window']
    assert '::warning::' not in capsys.readouterr().out


def test_summary_says_when_no_earlier_digest_was_found():
    """A 7-day window without an earlier digest gets one sentence in the post summary."""
    data = _data()
    want = ' No earlier digest was found; this digest covers the last 7 days.'
    assert want not in render.summary(data, 'https://run')
    data['window']['no_earlier'] = True
    assert render.summary(data, 'https://run').count(want) == 1


def test_a_group_of_added_registry_lines_stays_a_dataset_list():
    """10 added registry lines merge into one dataset list fact, which a results entry cannot cite alone."""
    new = ''.join(f'f{i}.dat md5:{i:02d}\n' for i in range(10))
    got = facts.group_facts(facts.diff_file(REGISTRY, None, new))
    assert [(f['kind'], f['change'], len(f['members'])) for f in got] == [
        ('dataset list', 'added', 10)
    ]
    fact = {**got[0], 'id': 'F1', 'pr': 'fwl-io#90'}
    data = _data(prs=[_pr('fwl-io#90')], fact_list=[fact])
    data['repos'] = [*data['repos'], FWL]
    entry = _entry(prs=['fwl-io#90'], title='New iron files', text='The iron files are new.')
    fails = check.check(data, _draft(entry))
    assert any('a results entry cites no fact or release' in f for f in fails), fails


def test_an_entry_on_a_registry_fact_can_name_its_dataset():
    """The dataset stem of a registry key is a form of the fact, so naming paleos_iron passes."""
    key = 'interior.eos.paleos_iron:iron.dat'
    assert {'paleos_iron', 'interior.eos.paleos_iron', key} <= check.key_forms({key})
    fact = {
        **_fact(pr='fwl-io#90', key=key, old='md5:aa', new='md5:bb'),
        'kind': 'dataset file',
    }
    data = _data(prs=[_pr('fwl-io#90')], fact_list=[fact])
    data['repos'] = [*data['repos'], FWL]
    data['known_keys'] = ['interior.eos.paleos_iron', key]
    for name in ('paleos_iron', 'interior.eos.paleos_iron'):
        entry = _entry(
            prs=['fwl-io#90'], title='New iron sums', text=f'The {name} table changed.'
        )
        assert check.check(data, _draft(entry)) == [], name


def test_attach_facts_reads_no_removal_without_a_file_list_or_a_file_at_the_commit():
    """A commit with no file list and no file at its id is unreadable, not a removal."""
    files = {(PALEOS, 'pyproject.toml', 'p1'): '[project]\ndependencies = ["numpy>=1"]\n'}
    data = {'prs': [], 'commits': [_commit(files=[], files_truncated=True)]}
    facts.attach_facts(_FakeGH(files=files), data, {'tracked': {}})
    assert data['facts'] == []
    assert data['facts_unreadable'] == [
        {
            'pr': 'PALEOS:c1',
            'file': 'pyproject.toml',
            'error': 'no file list and no file at the commit',
        }
    ]
    cut = _commit(files=['a.py'] * 300, files_truncated=True)
    data = {'prs': [], 'commits': [cut]}
    facts.attach_facts(_FakeGH(files=files), data, {'tracked': {}})
    assert [f['change'] for f in data['facts']] == ['removed']


def test_manifest_map_needs_a_zenodo_doi_as_text():
    """A table whose zenodo value is not text is no dataset."""
    text = '[settings]\nzenodo = true\n\n[d]\nzenodo = "10.5281/zenodo.1"\n'
    assert facts.manifest_map(text) == {'d': {'zenodo': '10.5281/zenodo.1'}}


def test_render_prints_dataset_facts_under_data():
    """In a section entry, dataset facts follow Data: and config facts follow Settings:."""
    data, entry = _dataset_case('dataset', 'zenodo')
    data['facts'].append({**_fact('F2', pr='fwl-io#90'), 'file': facts.CONFIG_SCHEMA})
    entry.update(section='data', facts=['F1', 'F2'])
    body, _ = _render(_draft(entry), data)
    assert (
        body.count(
            'Data: `interior.eos.paleos_iron` zenodo: `10.5281/zenodo.1` → `10.5281/zenodo.2`.'
        )
        == 1
    ), body
    assert body.count('Settings: `interior_energetics.grain_size`: `0.1` → `0.001`.') == 1
    entry['facts'] = ['F1']
    body, _ = _render(_draft(entry), data)
    assert 'Settings:' not in body


def test_live_state_stops_at_the_first_empty_page(monkeypatch):
    """A page after an empty page is not read, so it cannot move the window end."""
    monkeypatch.setattr(collect, 'ARTIFACT_PAGES', 3)
    rest = {
        f'{_ARTS}1': {'artifacts': [_art(2)]},
        f'{_ARTS}2': {'artifacts': []},
        f'{_ARTS}3': {'artifacts': [_art(3)]},
        f'https://api.github.com/repos/{HOME}/actions/runs/102': _run(),
        f'https://api.github.com/repos/{HOME}/actions/runs/103': _run(),
    }
    zips = {(2, 'digest.json'): _doc(), (3, 'digest.json'): _doc('2026-12-07T22:23:00Z')}
    gh = _FakeGH(rest=rest, zips=zips)
    assert (collect.live_state(gh, HOME) or {}).get('until') == '2026-11-30T22:23:00Z'


def test_live_state_refuses_a_run_without_an_update_time():
    """A run answer without updated_at gives no bound for the window end, so it is not used."""
    run = {k: v for k, v in _run().items() if k != 'updated_at'}
    gh = _live_gh(
        [_art(2), _art(3)], {2: run, 3: _run()}, {2: _doc('2026-12-07T22:23:00Z'), 3: _doc()}
    )
    assert (collect.live_state(gh, HOME) or {}).get('until') == '2026-11-30T22:23:00Z'


def test_decide_takes_a_branch_named_main_elsewhere_as_a_dry_run():
    """Only refs/heads/main is the default branch; tl/main is not."""
    args = ({'publish': True}, 'schedule', False, False)
    assert post.decide(*args, 'refs/heads/main', '1')
    assert post.decide(*args, 'refs/heads/tl/main', '1') is False
    assert post.decide(*args, 'refs/tags/main', '1') is False


def test_decide_command_without_the_runner_variables(tmp_path, capsys, monkeypatch):
    """Without GITHUB_REF the run is not on main; without GITHUB_RUN_ATTEMPT it is a first attempt."""
    src = tmp_path / 'c.json'
    data = _data()
    data['window']['backdated'] = False
    src.write_text(json.dumps(data))
    args = ['decide', str(src), '--event', 'schedule', '--post-input', 'false']
    monkeypatch.setattr(post, 'load_settings', lambda: {**_VALID, 'publish': True})
    monkeypatch.delenv('GITHUB_RUN_ATTEMPT', raising=False)
    monkeypatch.setenv('GITHUB_REF', 'refs/heads/main')
    post.main(args)
    assert capsys.readouterr().out.strip() == 'live=true'
    monkeypatch.delenv('GITHUB_REF')
    post.main(args)
    assert capsys.readouterr().out.strip() == 'live=false'


def test_summary_puts_the_no_earlier_sentence_after_the_commits_not_read():
    """The summary reads: counts, commits not read, no earlier digest, then the model reading."""
    data = _data()
    data['repos'] = [*data['repos'], PALEOS]
    data['commits_left_out'] = {PALEOS: 2}
    data['window']['no_earlier'] = True
    text = render.summary(data, 'https://run')
    want = f'{_not_read(2)} No earlier digest was found; this digest covers the last 7 days. The model'
    assert text.count(want) == 1, text
    data['window']['no_earlier'] = False
    assert 'No earlier digest' not in render.summary(data, 'https://run')


@pytest.mark.parametrize('kind', ['dataset', 'dataset file', 'dataset list'])
def test_render_prints_every_dataset_kind_under_data(kind):
    """A dataset, a registry file and an added or removed dataset all follow Data:."""
    data, entry = _dataset_case(kind, 'zenodo')
    entry.update(section='data')
    body, _ = _render(_draft(entry), data)
    assert body.count('\nData: `interior.eos.paleos_iron` zenodo: ') == 1, body
    assert 'Settings:' not in body
