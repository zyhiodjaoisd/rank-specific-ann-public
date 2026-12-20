"""Fast offline tests. No copy of the 1M matrix is required."""
import hashlib, io, json, os, tempfile, unittest
from pathlib import Path
import faiss, numpy as np
import indexes
from evaluate import metrics, complete, two_hop
from exact import top16
from fetch import acquire
from graph import links
from shared import HERE, PINS, check, read, sha, verify

class Tests(unittest.TestCase):
    def test_bad_raw(self):
        with tempfile.TemporaryDirectory() as d:
            raw = Path(d)
            f = raw / "bge.onnx"
            f.write_bytes(b"wrong model")
            with self.assertRaises(ValueError):
                acquire(raw,"bge.onnx",True)
            self.assertEqual(f.read_bytes(),b"wrong model")
            with self.assertRaises(FileNotFoundError):
                acquire(raw,"musique.jsonl")

    def test_selection(self):
        for name in ("development.json","exclusions.json"):
            verify(HERE / name, PINS[name])
        dev = read(HERE / "development.json")
        self.assertEqual(len(dev),1558)
        self.assertEqual(len({u for _,u in dev}),1558)
        self.assertEqual(len(PINS["blocks"]),100)
        risk = read(HERE / "comparison.json")
        self.assertEqual(len(risk),12)
        self.assertEqual(sum(len(v) for v in risk.values()),75)

    def test_seed_protocol(self):
        for seed in (11,23,37):
            pin = PINS["index"][str(seed)]
            order = np.random.default_rng(17120000+seed).permutation(1000000)
            for arm in "CDE":
                self.assertEqual(indexes.digest(order),pin[arm]["order_sha"])
            buf = io.BytesIO()
            np.save(buf,order.astype(np.int32))
            self.assertEqual(hashlib.sha256(buf.getbuffer()).hexdigest(),pin["order"])
            sample = 13122026 if seed == 11 else seed
            ids = np.sort(np.random.default_rng(sample).choice(1000000,65536,replace=False))
            self.assertEqual(indexes.digest(ids),pin["P"]["train_sha"])

    def test_wrong_blas_threads(self):
        from unittest.mock import patch
        with patch.dict(os.environ,{"OPENBLAS_NUM_THREADS":"1"}):
            with self.assertRaisesRegex(ValueError,"OPENBLAS_NUM_THREADS"):
                indexes.train_pq(None,11,{},{})

    def test_strict_drift_detection(self):
        from verify import differs
        rec = dict(archive_identical=True,settings=5,matching_settings=5)
        rows = [dict(complete_delta=0,correct5_delta=0,complete=1391)]
        self.assertFalse(differs(rec,rows))
        self.assertTrue(differs(dict(rec,archive_identical=False),rows))
        self.assertTrue(differs(dict(rec,matching_settings=4),rows))
        self.assertTrue(differs(rec,[dict(rows[0],complete_delta=-1)]))

    def test_ties(self):
        self.assertEqual(top16(np.ones(32)).tolist(), list(range(16)))
        self.assertEqual(links(2,"alpha beta alpha",{"alpha":{None:{0,2},"beta":{None:{4,3}}}}),[0,3,4])

    def test_restore1(self):
        docs = np.eye(8,dtype=np.float32)
        q = np.eye(8,dtype=np.float32)[:1]
        ids = np.array([[1,2,3,4,5]],dtype=np.int32)
        graph = {i:np.array([],dtype=np.int64) for i in range(8)}
        fix, paths = two_hop(ids,q,graph,docs,np.array([0]))
        self.assertEqual(fix.tolist(),[[0,1,2,3,4]])
        gold = np.array([[0,1,-1]])
        self.assertFalse(complete(paths[0],gold)[0])
        self.assertTrue(complete(paths[1],gold)[0])

    def test_compact_roundtrip_and_corruption(self):
        faiss.omp_set_num_threads(1)
        rng = np.random.default_rng(11)
        docs = rng.normal(size=(4096,32)).astype("float32")
        order = rng.permutation(len(docs)).astype("int32")
        h = faiss.IndexHNSWFlat(32,8,faiss.METRIC_INNER_PRODUCT)
        h.add(docs[order])
        src = faiss.serialize_index(h)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            f = out / "11_C.head"
            got = indexes.compact(h, f, len(src), docs.nbytes)
            self.assertEqual(got, indexes.digest(src))
            self.assertEqual(f.stat().st_size, len(src)-docs.nbytes)
            meta = dict(seed=11,arm="C",stored_sha=sha(f),sha=got,bytes=len(src))
            from unittest.mock import patch
            with patch.object(indexes, "load_order", return_value=order):
                h2 = indexes.restore(out,meta,docs)
                self.assertTrue(np.array_equal(h.search(docs[:32],5)[1],h2.search(docs[:32],5)[1]))
                dest = out / "standalone.index"
                indexes.restore(out,meta,docs,dest)
                self.assertEqual(sha(dest),got)
                with self.assertRaises(ValueError):
                    indexes.restore(out,meta,docs,dest)
                docs[0,0] += 1
                with self.assertRaises(ValueError):
                    indexes.restore(out,meta,docs)
                f.write_bytes(b"corrupt")
                with self.assertRaises(ValueError):
                    indexes.restore(out,meta,docs)

if __name__ == "__main__":
    unittest.main(verbosity=2)
