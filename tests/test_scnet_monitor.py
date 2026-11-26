import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys

spec = importlib.util.spec_from_file_location('scnet_monitor', Path(__file__).parents[1] / 'deploy/scnet_monitor/monitor.py')
monitor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(monitor)


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.job = {'id': 'sample', 'tasks': ['a', 'b']}
        self.result = {'job_id': 'sample', 'tasks': [
            {'id': 'a', 'state': 'complete', 'exit_code': 0},
            {'id': 'b', 'state': 'complete', 'exit_code': 0}],
            'writers_done': True,
            'artifacts': [{'name': 'result.bin', 'size': 3, 'sha256': monitor.digest(b'abc')}]}

    def test_every_task_and_writer_must_finish(self):
        self.assertTrue(monitor.validate_completion(self.job, self.result))
        for key, value in [('tasks', self.result['tasks'][:1]), ('writers_done', False)]:
            changed = copy.deepcopy(self.result)
            changed[key] = value
            self.assertFalse(monitor.validate_completion(self.job, changed))
        failed = copy.deepcopy(self.result)
        failed['tasks'][1]['exit_code'] = 1
        self.assertFalse(monitor.validate_completion(self.job, failed))
        bad = copy.deepcopy(self.result)
        bad['artifacts'][0]['name'] = '../foreign'
        with self.assertRaises(ValueError):
            monitor.validate_completion(self.job, bad)
        bad['artifacts'][0]['name'] = 'return_manifest.json'
        with self.assertRaises(ValueError):
            monitor.validate_completion(self.job, bad)

    def test_corrupt_local_file_never_acknowledges_cleanup(self):
        collector_spec = importlib.util.spec_from_file_location('scnet_collector', Path(__file__).parents[1] / 'scripts/collect_scnet_results.py')
        collector = importlib.util.module_from_spec(collector_spec)
        collector_spec.loader.exec_module(collector)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'result.bin').write_bytes(b'bad')
            with patch.object(sys, 'argv', ['collect', '--job', 'sample', '--dest', tmp]), \
                    patch.object(collector.subprocess, 'run') as run:
                run.return_value.stdout = json.dumps(self.result)
                with self.assertRaises(ValueError):
                    collector.main()
                self.assertEqual(run.call_count, 1)

    def test_cleanup_requires_complete_receipt_and_unchanged_staging(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            spool = home / 'spool/sample'
            spool.mkdir(parents=True)
            (spool / 'result.bin').write_bytes(b'abc')
            monitor.atomic_json(spool / 'return_manifest.json', self.result)
            monitor.atomic_json(home / 'states/sample.json', {
                'phase': 'awaiting_ack', 'completion': self.result, 'events': []})
            receipt = {'job_id': 'sample', 'files': {'result.bin': monitor.digest(b'abc')}}
            with self.assertRaises(ValueError):
                monitor.acknowledge(home, 'sample', {'job_id': 'sample', 'files': {}})
            self.assertTrue((spool / 'result.bin').exists())
            (spool / 'result.bin').write_bytes(b'bad')
            with self.assertRaises(ValueError):
                monitor.acknowledge(home, 'sample', receipt)
            (spool / 'result.bin').write_bytes(b'abc')
            (spool / 'unrelated').write_text('preserve')
            with self.assertRaises(ValueError):
                monitor.acknowledge(home, 'sample', receipt)
            (spool / 'unrelated').unlink()
            monitor.acknowledge(home, 'sample', receipt)
            self.assertFalse(spool.exists())
            self.assertEqual(json.loads((home / 'states/sample.json').read_text())['phase'], 'cleaned')

    def test_oversize_return_stops_transfer_without_reading_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            job = dict(self.job, remote_dir='root/private_data/scnet-monitor-sample')
            result = copy.deepcopy(self.result)
            result['artifacts'][0]['size'] = 17 * 1024 * 1024
            monitor.atomic_json(home / 'states/sample.json', {
                'id': 'sample', 'phase': 'transfer_running', 'completion': result, 'events': []})
            c = monitor.Controller.__new__(monitor.Controller)
            c.home = home
            with patch.object(c, 'stop') as stop, patch.object(c, 'browser'), patch.object(c, 'read_remote') as read:
                c.process(job)
                stop.assert_called_once()
                read.assert_not_called()
            self.assertEqual(json.loads((home / 'states/sample.json').read_text())['phase'], 'needs_attention')


if __name__ == '__main__':
    unittest.main()
