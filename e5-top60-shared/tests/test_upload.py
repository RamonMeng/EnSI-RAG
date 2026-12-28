import copy
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

SCRIPT = Path(__file__).resolve().parents[1] / 'upload_from_server.py'
spec = importlib.util.spec_from_file_location('publisher', SCRIPT)
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)

class FakeAPI:
    def __init__(self, report, existing=False, wrong=False, published=False, foreign=False):
        self.events = []
        self.release = {'id': 10, 'tag_name': p.TAG, 'draft': not published,
                        'body': 'foreign' if foreign else p.MARKER} if existing else None
        self.asset = {'id': 20, 'name': p.ASSET, 'state': 'uploaded', 'size': report['bytes'],
                      'digest': 'sha256:' + ('0' * 64 if wrong else report['sha256'])}
        self.assets = [self.asset] if existing and not foreign else []
    def request(self, method, path, data=None, missing_ok=False):
        self.events.append((method, path, data))
        if '/tags/' in path: return self.release
        if '/assets?' in path: return self.assets
        if method == 'GET' and '/releases?' in path: return [self.release] if self.release else []
        if method == 'POST':
            assert data['draft'] is True and data['make_latest'] == 'false'
            self.release = {'id': 10, **data}; return self.release
        if method == 'PATCH':
            assert data == {'draft': False, 'make_latest': 'false'}
            self.release.update(data); return self.release
        raise AssertionError((method, path))
    def upload(self, release_id, path):
        self.events.append(('UPLOAD', release_id, path))
        assert self.release['draft'] is True
        self.assets.append(self.asset); return self.asset

class UploadTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='e5-upload-')
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / p.ASSET
        self.passages = []
        for i in range(60):
            row = {'passage_id': f'wiki18:{i}', 'corpus_row_id': i, 'title': f'Title {i}', 'text': f'Original text {i}.'}
            row['sha256'] = hashlib.sha256(p.canonical(row)).hexdigest()
            self.passages.append(row)
        self.queries = {}
        for d in ('hotpotqa', '2wiki', 'musique'):
            self.queries[d] = [{'dataset': d, 'question_id': d + '-001', 'question': 'Which original text?',
                'candidates': [{'rank': i+1, 'passage_id': f'wiki18:{i}', 'cosine_similarity': 1-i/100}
                               for i in range(60)]}]
    def fixture(self, mutate_bytes=False, extra=False):
        data = {'README_SHARED.md': b'Readme', 'consume.py': b'raise RuntimeError("MUST NOT RUN")'}
        for d, rows in self.queries.items():
            data[d + '.jsonl.gz'] = gzip.compress(b'\n'.join(p.canonical(r) for r in rows) + b'\n', mtime=0)
        data['passages.jsonl.gz'] = gzip.compress(b'\n'.join(p.canonical(r) for r in self.passages) + b'\n', mtime=0)
        m = {'complete': True, 'k': 60, 'datasets': {d: {'questions': 1} for d in self.queries},
             'files': {n: {'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest()} for n,b in data.items()},
             'corpus': {'rows': 100}, 'unique_passages': len(self.passages), 'total_questions': 3,
             'candidate_assignments': 180}
        if mutate_bytes: data['README_SHARED.md'] = b'Bad___'
        with zipfile.ZipFile(self.path, 'w') as z:
            z.writestr(p.PREFIX + 'manifest.json', p.canonical(m))
            for n,b in data.items(): z.writestr(p.PREFIX + n, b)
            if extra: z.writestr(p.PREFIX + 'unexpected.txt', b'Unexpected')
        return m
    def report(self): return p.verify_bundle(self.path, self.fixture())
    def test_valid_counts_text_and_no_archive_execution(self):
        r = self.report()
        self.assertEqual(r['questions'], dict.fromkeys(self.queries, 1))
        self.assertEqual(r['unique_passages'], 60)
        self.assertEqual(r['candidate_assignments'], 180)
    def test_truncated_zip(self):
        m = self.fixture(); self.path.write_bytes(self.path.read_bytes()[:-32])
        with self.assertRaises(zipfile.BadZipFile): p.verify_bundle(self.path, m)
    def test_wrong_expected_manifest(self):
        m = self.fixture(); m['total_questions'] = 4
        with self.assertRaisesRegex(ValueError, 'manifest differs'): p.verify_bundle(self.path, m)
    def test_file_checksum_mismatch(self):
        m = self.fixture(mutate_bytes=True)
        with self.assertRaisesRegex(ValueError, 'checksum mismatch'): p.verify_bundle(self.path, m)
    def test_extra_member(self):
        m = self.fixture(extra=True)
        with self.assertRaisesRegex(ValueError, 'seven expected'): p.verify_bundle(self.path, m)
    def test_empty_text(self):
        self.passages[0]['text'] = ' '
        m = self.fixture()
        with self.assertRaisesRegex(ValueError, 'Empty passage'): p.verify_bundle(self.path, m)
    def test_missing_reference(self):
        self.passages.pop()
        m = self.fixture()
        with self.assertRaisesRegex(ValueError, 'Missing referenced'): p.verify_bundle(self.path, m)
    def test_question_not_sixty(self):
        self.queries['hotpotqa'][0]['candidates'].pop()
        m = self.fixture()
        with self.assertRaisesRegex(ValueError, '60 candidates'): p.verify_bundle(self.path, m)
    def test_duplicate_question(self):
        self.queries['hotpotqa'].append(copy.deepcopy(self.queries['hotpotqa'][0]))
        m = self.fixture()
        with self.assertRaisesRegex(ValueError, 'duplicate question'): p.verify_bundle(self.path, m)
    def test_publish_draft_after_checksum(self):
        r = self.report(); api = FakeAPI(r)
        url = p.publish(api, self.path, r)
        self.assertIn('/releases/download/' + p.TAG, url)
        self.assertEqual([e[0] for e in api.events], ['GET','GET','POST','GET','UPLOAD','PATCH'])
    def test_hidden_draft_is_found_and_reused(self):
        r = self.report(); api = FakeAPI(r, existing=True)
        request = api.request
        def hide_draft(method, path, data=None, missing_ok=False):
            if '/tags/' in path:
                api.events.append((method, path, data)); return None
            return request(method, path, data=data, missing_ok=missing_ok)
        api.request = hide_draft
        p.publish(api, self.path, r)
        self.assertEqual([e[0] for e in api.events], ['GET','GET','GET','PATCH'])
    def test_expired_gh_login_uses_hidden_prompt(self):
        with patch.dict(p.os.environ, {}, clear=True), patch.object(p.shutil, 'which', return_value='/bin/gh'), \
             patch.object(p.subprocess, 'run', return_value=type('Status', (), {'returncode': 1})()) as run, \
             patch.object(p.sys.stdin, 'isatty', return_value=True), patch.object(p.getpass, 'getpass', return_value='new-token'):
            self.assertEqual(p.obtain_token(), 'new-token')
            self.assertEqual(run.call_count, 1)
            self.assertIn('status', run.call_args.args[0])
    def test_existing_same_asset_reused_without_upload(self):
        r = self.report(); api = FakeAPI(r, existing=True, published=True)
        p.publish(api, self.path, r)
        self.assertEqual([e[0] for e in api.events], ['GET','GET'])
    def test_existing_different_asset_never_overwritten(self):
        r = self.report(); api = FakeAPI(r, existing=True, wrong=True)
        with self.assertRaisesRegex(ValueError, 'SHA256'): p.publish(api, self.path, r)
        self.assertEqual([e[0] for e in api.events], ['GET','GET'])
    def test_upload_wrong_checksum_stays_draft(self):
        r = self.report(); api = FakeAPI(r, wrong=True)
        with self.assertRaisesRegex(ValueError, 'SHA256'): p.publish(api, self.path, r)
        self.assertTrue(api.release['draft'])
        self.assertFalse(any(e[0] == 'PATCH' for e in api.events))
    def test_foreign_release_not_touched(self):
        r = self.report(); api = FakeAPI(r, existing=True, foreign=True)
        with self.assertRaisesRegex(ValueError, 'another publication'): p.publish(api, self.path, r)
        self.assertEqual([e[0] for e in api.events], ['GET'])
    def test_changed_file_not_uploaded(self):
        r = self.report(); self.path.write_bytes(b'changed')
        api = FakeAPI(r)
        with self.assertRaisesRegex(ValueError, 'changed since'): p.publish(api, self.path, r)
        self.assertFalse(any(e[0] == 'UPLOAD' for e in api.events))
    def test_check_only_never_authenticates(self):
        m = self.fixture(); expected = Path(self.temp.name) / 'expected_manifest.json'
        expected.write_bytes(p.canonical(m))
        with patch.object(p, 'obtain_token', side_effect=AssertionError('No authentication allowed')), \
             patch.object(p.sys, 'argv', ['u', '--bundle', str(self.path), '--expected-manifest', str(expected), '--check-only']):
            self.assertEqual(p.main(), 0)


class FolderAPI:
    def __init__(self, contents, existing=False, different=False, concurrent=False):
        self.contents, self.existing = contents, existing
        self.different, self.concurrent = different, concurrent
        self.events, self.ref_reads = [], 0
    def request(self, method, path, data=None, missing_ok=False):
        self.events.append((method, path, data))
        if method == 'GET' and path.endswith('/git/ref/heads/main'):
            self.ref_reads += 1
            return {'object': {'sha': 'other' if self.concurrent and self.ref_reads > 1 else 'parent'}}
        if method == 'GET' and '/git/commits/' in path:
            return {'tree': {'sha': 'base-tree'}}
        if method == 'GET' and path.endswith('/contents/' + p.REPO_FOLDER + '?ref=parent'):
            return [] if self.existing else None
        if method == 'GET' and '/contents/' + p.REPO_FOLDER + '/' in path:
            name = path.split('/contents/' + p.REPO_FOLDER + '/', 1)[1].split('?')[0]
            value = self.contents[name] + ('different' if self.different else '')
            return {'type': 'file', 'encoding': 'base64', 'content': p.base64.b64encode(value.encode()).decode()}
        if method == 'POST' and path.endswith('/git/trees'): return {'sha': 'new-tree'}
        if method == 'POST' and path.endswith('/git/commits'): return {'sha': 'new-commit'}
        if method == 'PATCH' and path.endswith('/git/refs/heads/main'): return {'object': {'sha': data['sha']}}
        raise AssertionError((method, path))

class FolderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='e5-folder-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.contents = {name: 'File ' + name + '\n' for name in p.PUBLISH_FILES}
        for name, text in self.contents.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        (self.root / '.env').write_text('PRIVATE_MUST_NOT_BE_READ')
    def test_new_folder_commit_allowlist_preserves_base_no_force(self):
        api = FolderAPI(self.contents)
        self.assertEqual(p.publish_folder(api, self.root), 'new-commit')
        tree = next(d for m,path,d in api.events if m == 'POST' and path.endswith('/git/trees'))
        self.assertEqual(tree['base_tree'], 'base-tree')
        self.assertEqual({x['path'] for x in tree['tree']}, {p.REPO_FOLDER + '/' + n for n in p.PUBLISH_FILES})
        commit = next(d for m,path,d in api.events if m == 'POST' and path.endswith('/git/commits'))
        self.assertEqual(commit['parents'], ['parent'])
        self.assertEqual(commit['tree'], 'new-tree')
        self.assertEqual(api.events[-1][2], {'sha': 'new-commit', 'force': False})
        self.assertNotIn('PRIVATE_MUST_NOT_BE_READ', repr(api.events))
    def test_same_folder_reused_without_writes(self):
        api = FolderAPI(self.contents, existing=True)
        self.assertEqual(p.publish_folder(api, self.root), 'parent')
        self.assertTrue(all(e[0] == 'GET' for e in api.events))
    def test_different_folder_files_never_overwritten(self):
        api = FolderAPI(self.contents, existing=True, different=True)
        with self.assertRaisesRegex(ValueError, 'differs'): p.publish_folder(api, self.root)
        self.assertTrue(all(e[0] == 'GET' for e in api.events))
    def test_concurrent_main_advance_not_forced(self):
        api = FolderAPI(self.contents, concurrent=True)
        with self.assertRaisesRegex(ValueError, 'main changed'): p.publish_folder(api, self.root)
        self.assertFalse(any(e[0] == 'PATCH' for e in api.events))
    def test_missing_publisher_file_fails_before_network(self):
        (self.root / 'consume.py').unlink()
        api = FolderAPI(self.contents)
        with self.assertRaisesRegex(ValueError, 'Missing'): p.publish_folder(api, self.root)
        self.assertEqual(api.events, [])

if __name__ == '__main__': unittest.main(buffer=True)
