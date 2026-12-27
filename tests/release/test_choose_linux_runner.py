"""The Linux builds take the temporary runner only while one with its label is online and free."""
import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location('chooser', Path(__file__).resolve().parents[2] /
                                             '.github/scripts/choose-linux-runner.py')
CHOOSER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHOOSER)
LABEL, HOSTED = CHOOSER.LABEL, CHOOSER.HOSTED
ONLINE = [('online', False, {'self-hosted', 'Linux', 'X64', LABEL})]
BUSY = [('online', True, {'self-hosted', LABEL})]
OFFLINE = [('offline', False, {'self-hosted', LABEL})]
OTHER = [('online', False, {'self-hosted', 'gpu'})]


def label(choice='configured', configured='', fork=False, runners=None):
    return CHOOSER.choose(choice, configured, fork, runners)[0]


class ChooseLinuxRunnerTest(unittest.TestCase):
    def test_online_runner_with_the_label(self):
        for configured in ('', 'auto', LABEL):
            self.assertEqual(label(configured=configured, runners=ONLINE), LABEL)
            self.assertEqual(label(configured=configured, runners=OFFLINE + ONLINE), LABEL)
            self.assertEqual(label(configured=configured, runners=BUSY + ONLINE), LABEL)

    def test_hosted_without_a_free_runner_with_the_label(self):
        for configured in ('', 'auto', LABEL):
            for runners in ([], OFFLINE, OTHER, BUSY, BUSY + OTHER):
                self.assertEqual(label(configured=configured, runners=runners), HOSTED)

    def test_unreadable_list_trusts_the_variable(self):
        self.assertEqual(label(configured=LABEL), LABEL)
        self.assertEqual(label(configured='auto'), HOSTED)
        self.assertEqual(label(), HOSTED)

    def test_forks_hosted_variable_and_dispatch(self):
        self.assertEqual(label(fork=True, runners=ONLINE), HOSTED)
        self.assertEqual(label(configured=HOSTED, runners=ONLINE), HOSTED)
        self.assertEqual(label(choice=HOSTED, configured=LABEL, runners=ONLINE), HOSTED)
        self.assertEqual(label(choice=LABEL, runners=[]), LABEL)

    def test_unknown_names(self):
        with self.assertRaises(ValueError):
            label(choice='windows-2022')
        with self.assertRaises(ValueError):
            label(configured='ubuntu-24.04', runners=ONLINE)


if __name__ == '__main__':
    unittest.main()
