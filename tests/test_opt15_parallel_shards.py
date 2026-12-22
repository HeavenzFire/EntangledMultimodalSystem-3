import hashlib
import unittest

from heavenzfire.optimization.parallel_shards import (
    Verdict,
    verify_shards,
)


class ParallelShardVerificationTests(unittest.TestCase):
    def test_parallel_results_preserve_input_order_and_hashes(self):
        shards = [b"first", b"second", b"third"]
        report = verify_shards(shards, [lambda payload: True], max_workers=3)
        self.assertEqual([item.index for item in report.shards], [0, 1, 2])
        self.assertEqual(
            [item.sha256 for item in report.shards],
            [hashlib.sha256(item).hexdigest() for item in shards],
        )
        self.assertEqual(report.consensus, Verdict.ALLOW)
        self.assertEqual(report.total_bytes, sum(map(len, shards)))

    def test_deny_dominates_allow(self):
        report = verify_shards(
            [b"payload"],
            [lambda _: True, lambda _: False],
            max_workers=2,
        )
        self.assertEqual(report.shards[0].consensus, Verdict.DENY)
        self.assertEqual(report.consensus, Verdict.DENY)

    def test_verifier_exception_becomes_abstain(self):
        def unavailable(_):
            raise RuntimeError("verifier unavailable")

        report = verify_shards([b"payload"], [lambda _: True, unavailable], 2)
        self.assertEqual(report.consensus, Verdict.ABSTAIN)
        self.assertTrue(report.shards[0].errors)
        self.assertEqual(
            report.shards[0].verdicts,
            (Verdict.ALLOW, Verdict.ABSTAIN),
        )

    def test_empty_shards_abstain(self):
        report = verify_shards([], [lambda _: True], 1)
        self.assertEqual(report.consensus, Verdict.ABSTAIN)
        self.assertEqual(report.shard_count, 0)

    def test_invalid_worker_count_and_verifier_list(self):
        with self.assertRaises(ValueError):
            verify_shards([b"x"], [lambda _: True], 0)
        with self.assertRaises(ValueError):
            verify_shards([b"x"], [], 1)
        with self.assertRaises(ValueError):
            verify_shards([b"x"], [lambda _: True], 1, max_in_flight=0)

    def test_rejects_non_bytes_shard(self):
        with self.assertRaises(TypeError):
            verify_shards(["not bytes"], [lambda _: True], 1)

    def test_opt14_jsonl_payloads_can_be_verified_as_independent_shards(self):
        from optimizations.opt14_streaming_memory import parse_chunks

        shards = [b'{"id":1}\n{"id":2}\n', b'{"id":3}\n']
        def valid_jsonl_with_opt14(payload):
            return len(list(parse_chunks([payload]))) > 0

        def valid_jsonl_independent(payload):
            import json
            records = [line for line in payload.splitlines() if line.strip()]
            return bool(records) and all(
                isinstance(json.loads(line.decode("utf-8")), dict)
                for line in records
            )

        report = verify_shards(
            shards,
            [valid_jsonl_with_opt14, valid_jsonl_independent],
            max_workers=2,
        )
        self.assertEqual(report.consensus, Verdict.ALLOW)
        self.assertEqual(report.shard_count, 2)


if __name__ == "__main__":
    unittest.main()
