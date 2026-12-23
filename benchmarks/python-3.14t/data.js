window.BENCHMARK_DATA = {
  "lastUpdate": 1798016280556,
  "repoUrl": "https://github.com/AzHicham/dataloader-rs",
  "entries": {
    "Python benchmarks (3.14t)": [
      {
        "commit": {
          "author": {
            "email": "hicham.azimani@owkin.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "committer": {
            "email": "hicham.azimani@owkin.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "distinct": true,
          "id": "21a1d470a226ef26029810d8293092bd1188f572",
          "message": "ci: improve bench",
          "timestamp": "2026-04-05T09:02:06+01:00",
          "tree_id": "d9a119d68128ee709f9dbba24037ca6ad1b65201",
          "url": "https://github.com/AzHicham/dataloader-rs/commit/21a1d470a226ef26029810d8293092bd1188f572"
        },
        "date": 1775377547792,
        "tool": "pytest",
        "benches": [
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[1]",
            "value": 1141.305228632255,
            "unit": "iter/sec",
            "range": "stddev: 0.000023038467102675795",
            "extra": "mean: 876.1897999875146 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[64]",
            "value": 3989.343664608477,
            "unit": "iter/sec",
            "range": "stddev: 0.000010946884076222735",
            "extra": "mean: 250.6678000372631 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[4096]",
            "value": 4000.4736560782285,
            "unit": "iter/sec",
            "range": "stddev: 0.000012046992213199256",
            "extra": "mean: 249.97040000016565 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[1]",
            "value": 1.0657573418127078,
            "unit": "iter/sec",
            "range": "stddev: 0.26761370829667047",
            "extra": "mean: 938.2998932000191 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[64]",
            "value": 127.10442991428806,
            "unit": "iter/sec",
            "range": "stddev: 0.0010078585083204865",
            "extra": "mean: 7.867546400029823 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[4096]",
            "value": 1075.4538415171623,
            "unit": "iter/sec",
            "range": "stddev: 0.000045822164347346377",
            "extra": "mean: 929.8400000034235 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[1]",
            "value": 10.403140243640285,
            "unit": "iter/sec",
            "range": "stddev: 0.006025119878647131",
            "extra": "mean: 96.12482160002855 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[4]",
            "value": 10.822130806433263,
            "unit": "iter/sec",
            "range": "stddev: 0.0014959961014070916",
            "extra": "mean: 92.40324459999556 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[16]",
            "value": 10.866699125501249,
            "unit": "iter/sec",
            "range": "stddev: 0.0005211371837837231",
            "extra": "mean: 92.02426499996363 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_sequential",
            "value": 1618.2858533475326,
            "unit": "iter/sec",
            "range": "stddev: 0.000015786348733889488",
            "extra": "mean: 617.9378000069846 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_shuffle",
            "value": 1456.5492426250746,
            "unit": "iter/sec",
            "range": "stddev: 0.0000685631712782858",
            "extra": "mean: 686.5541999786728 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[0]",
            "value": 5.902053990453788,
            "unit": "iter/sec",
            "range": "stddev: 0.00016104475420198128",
            "extra": "mean: 169.43254019997767 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[1]",
            "value": 5.719164089355554,
            "unit": "iter/sec",
            "range": "stddev: 0.00020224589185691025",
            "extra": "mean: 174.85072720000971 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[4]",
            "value": 10.82582132117643,
            "unit": "iter/sec",
            "range": "stddev: 0.00015286335818634806",
            "extra": "mean: 92.37174440002036 msec\nrounds: 5"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "hicham.azimani@owkin.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "committer": {
            "email": "hicham.azimani@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "distinct": true,
          "id": "6792398e971b3a53ac0da20ea6b56410f646c3c6",
          "message": "feat(python): add .pyi stub file for IDE type hints and inline documentation",
          "timestamp": "2026-04-06T21:09:46+01:00",
          "tree_id": "3949357e76bc6cd8b7263ae4f06ee04f1c00f3e0",
          "url": "https://github.com/AzHicham/dataloader-rs/commit/6792398e971b3a53ac0da20ea6b56410f646c3c6"
        },
        "date": 1775506257094,
        "tool": "pytest",
        "benches": [
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[1]",
            "value": 1200.3072786652917,
            "unit": "iter/sec",
            "range": "stddev: 0.000024149350074753422",
            "extra": "mean: 833.1199999986438 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[64]",
            "value": 4090.6788972350278,
            "unit": "iter/sec",
            "range": "stddev: 0.000009311685115831032",
            "extra": "mean: 244.4582000009632 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[4096]",
            "value": 3792.0471669878216,
            "unit": "iter/sec",
            "range": "stddev: 0.000033074127433700835",
            "extra": "mean: 263.7098000008109 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[1]",
            "value": 2.0310902485952,
            "unit": "iter/sec",
            "range": "stddev: 0.1431506969913562",
            "extra": "mean: 492.3464138000014 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[64]",
            "value": 176.34013387886452,
            "unit": "iter/sec",
            "range": "stddev: 0.00048451355796200646",
            "extra": "mean: 5.670858799999223 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[4096]",
            "value": 1166.8385419841213,
            "unit": "iter/sec",
            "range": "stddev: 0.00005713542331921186",
            "extra": "mean: 857.016599999838 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[1]",
            "value": 14.725733160974126,
            "unit": "iter/sec",
            "range": "stddev: 0.0006036458724470182",
            "extra": "mean: 67.90833359999908 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[4]",
            "value": 14.718426738182089,
            "unit": "iter/sec",
            "range": "stddev: 0.000199183778710688",
            "extra": "mean: 67.94204419999801 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[16]",
            "value": 16.48653848413704,
            "unit": "iter/sec",
            "range": "stddev: 0.010146312833727895",
            "extra": "mean: 60.655546400002436 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_sequential",
            "value": 1503.6852317581588,
            "unit": "iter/sec",
            "range": "stddev: 0.00008209781674589693",
            "extra": "mean: 665.0328000034733 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_shuffle",
            "value": 1543.9151217171764,
            "unit": "iter/sec",
            "range": "stddev: 0.000014463811758423913",
            "extra": "mean: 647.7040000021361 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[0]",
            "value": 5.902642260079976,
            "unit": "iter/sec",
            "range": "stddev: 0.0001424989768745636",
            "extra": "mean: 169.41565419999733 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[1]",
            "value": 5.709006951147554,
            "unit": "iter/sec",
            "range": "stddev: 0.0003505275737697834",
            "extra": "mean: 175.1618116000003 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[4]",
            "value": 21.709739412003636,
            "unit": "iter/sec",
            "range": "stddev: 0.00018896378596551983",
            "extra": "mean: 46.06227560000491 msec\nrounds: 5"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "29139614+renovate[bot]@users.noreply.github.com",
            "name": "renovate[bot]",
            "username": "renovate[bot]"
          },
          "committer": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "distinct": true,
          "id": "d0ac62344106368c4486330737ad2834c5f6d107",
          "message": "fix(deps): update cargo",
          "timestamp": "2026-07-06T14:19:21+01:00",
          "tree_id": "6ff1b9647383b0a3176a98f3e91dd77cd4020f2c",
          "url": "https://github.com/AzHicham/dataloader-rs/commit/d0ac62344106368c4486330737ad2834c5f6d107"
        },
        "date": 1783344108756,
        "tool": "pytest",
        "benches": [
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[1]",
            "value": 1119.9030970183312,
            "unit": "iter/sec",
            "range": "stddev: 0.000017412423333255666",
            "extra": "mean: 892.9344000051742 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[64]",
            "value": 4037.660062972064,
            "unit": "iter/sec",
            "range": "stddev: 0.000010940161272096916",
            "extra": "mean: 247.6681999979746 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[4096]",
            "value": 3890.996079376129,
            "unit": "iter/sec",
            "range": "stddev: 0.000013429561432387305",
            "extra": "mean: 257.0036000037135 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[1]",
            "value": 2.1874696153634696,
            "unit": "iter/sec",
            "range": "stddev: 0.13016172575458831",
            "extra": "mean: 457.14920699999766 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[64]",
            "value": 262.7443213459504,
            "unit": "iter/sec",
            "range": "stddev: 0.0004259971608871121",
            "extra": "mean: 3.8059814000064307 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[4096]",
            "value": 1178.8738265391844,
            "unit": "iter/sec",
            "range": "stddev: 0.000049787601572480215",
            "extra": "mean: 848.2672000070579 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[1]",
            "value": 20.56546625025374,
            "unit": "iter/sec",
            "range": "stddev: 0.0009826363668153828",
            "extra": "mean: 48.62520440000537 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[4]",
            "value": 20.969448381844735,
            "unit": "iter/sec",
            "range": "stddev: 0.0006090836444219792",
            "extra": "mean: 47.68842659999564 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[16]",
            "value": 21.13951015924477,
            "unit": "iter/sec",
            "range": "stddev: 0.0007271957953833081",
            "extra": "mean: 47.304785800000104 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_sequential",
            "value": 1586.4534642492283,
            "unit": "iter/sec",
            "range": "stddev: 0.000020371065697912214",
            "extra": "mean: 630.3367999976217 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_shuffle",
            "value": 1548.5063417505173,
            "unit": "iter/sec",
            "range": "stddev: 0.00001436716660687871",
            "extra": "mean: 645.783600000982 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[0]",
            "value": 5.897650767302313,
            "unit": "iter/sec",
            "range": "stddev: 0.00007167660863288734",
            "extra": "mean: 169.55903960000285 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[1]",
            "value": 5.703180552810383,
            "unit": "iter/sec",
            "range": "stddev: 0.00014064576049516194",
            "extra": "mean: 175.3407578000008 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[4]",
            "value": 20.945878505875807,
            "unit": "iter/sec",
            "range": "stddev: 0.00281500680097496",
            "extra": "mean: 47.742089200005466 msec\nrounds: 5"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "noreply@anthropic.com",
            "name": "Claude",
            "username": "claude"
          },
          "committer": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "distinct": true,
          "id": "91cb838cff2aaabe075f068f2832935dbdfd8dcd",
          "message": "fix: share dataset/collator via Arc and remove all unsafe code\n\nWorkers previously held raw pointers to the loader's dataset and collator,\nrelying on DataLoaderIter's Drop to join them before the borrow ended.\nLeaking the iterator (e.g. mem::forget) from safe code let workers read\nfreed memory. The loader now stores Arc<D>/Arc<C> and each worker holds a\nclone, so the crate is #![forbid(unsafe_code)]. DataLoaderIter no longer\ncarries a lifetime, which also removes the Python-only OwnedDataLoaderIter.\n\nAlso fix a deadlock when a threaded Python iterator is dropped: PyO3 never\ninvoked __del__, so Drop joined workers while holding the GIL that workers\ninside __getitem__ were waiting for. Drop now detaches before joining.\n\nBenchmarks (interleaved A/B, 2 rounds) show no measurable change.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\nClaude-Session: https://claude.ai/code/session_017eJkQ4peEFnnwbBFmW44KN",
          "timestamp": "2026-10-24T10:25:17+01:00",
          "tree_id": "ac3514abc763acf792321f43c116158921dc02a7",
          "url": "https://github.com/AzHicham/dataloader-rs/commit/91cb838cff2aaabe075f068f2832935dbdfd8dcd"
        },
        "date": 1792834111500,
        "tool": "pytest",
        "benches": [
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[1]",
            "value": 1165.9852260529378,
            "unit": "iter/sec",
            "range": "stddev: 0.00001913566156053769",
            "extra": "mean: 857.6437999863629 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[64]",
            "value": 4459.284944608902,
            "unit": "iter/sec",
            "range": "stddev: 0.000005594394641158145",
            "extra": "mean: 224.2512000066199 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[4096]",
            "value": 4436.88793140591,
            "unit": "iter/sec",
            "range": "stddev: 0.00002175754620135076",
            "extra": "mean: 225.38319999512169 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[1]",
            "value": 1.9862511378439192,
            "unit": "iter/sec",
            "range": "stddev: 0.041334399341681566",
            "extra": "mean: 503.46100799997663 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[64]",
            "value": 308.5913434686613,
            "unit": "iter/sec",
            "range": "stddev: 0.000501612410562923",
            "extra": "mean: 3.240531600010854 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[4096]",
            "value": 1073.5651962102952,
            "unit": "iter/sec",
            "range": "stddev: 0.000019051941448061945",
            "extra": "mean: 931.4758000073198 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[1]",
            "value": 12.174238351829976,
            "unit": "iter/sec",
            "range": "stddev: 0.0028367946854528686",
            "extra": "mean: 82.14066220000404 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[4]",
            "value": 12.29915292634592,
            "unit": "iter/sec",
            "range": "stddev: 0.003579997071496181",
            "extra": "mean: 81.30641239998795 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[16]",
            "value": 12.366899849097821,
            "unit": "iter/sec",
            "range": "stddev: 0.0012686021219664183",
            "extra": "mean: 80.8610090000002 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_sequential",
            "value": 1788.4314239889502,
            "unit": "iter/sec",
            "range": "stddev: 0.000011559762468580185",
            "extra": "mean: 559.1492000121434 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_shuffle",
            "value": 1678.2736069385646,
            "unit": "iter/sec",
            "range": "stddev: 0.000015105907885929225",
            "extra": "mean: 595.8503999977438 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[0]",
            "value": 4.66937114464323,
            "unit": "iter/sec",
            "range": "stddev: 0.0018503519915890436",
            "extra": "mean: 214.1616010000007 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[1]",
            "value": 4.521289506671425,
            "unit": "iter/sec",
            "range": "stddev: 0.0014239105189641217",
            "extra": "mean: 221.17583900001136 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[4]",
            "value": 12.44888084934443,
            "unit": "iter/sec",
            "range": "stddev: 0.0007819933067175839",
            "extra": "mean: 80.32850600001211 msec\nrounds: 5"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "noreply@anthropic.com",
            "name": "Claude",
            "username": "claude"
          },
          "committer": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "distinct": true,
          "id": "ed1032ee6c80e74fbac261b30a7b8af94672b7a1",
          "message": "fix: raise a failing dataset __len__ instead of panicking\n\nDataset::len is infallible, so PyDataset::len panicked when __len__\nraised; Python saw a PanicException (a BaseException, which\n`except Exception` does not catch) instead of the real error.\n\nPyDataloader.__iter__ and __len__ now call __len__ fallibly first and\npropagate its exception.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\nClaude-Session: https://claude.ai/code/session_017eJkQ4peEFnnwbBFmW44KN",
          "timestamp": "2026-10-24T10:25:30+01:00",
          "tree_id": "fcc315d1c8da18eccd4a701facfe51c56aeb595a",
          "url": "https://github.com/AzHicham/dataloader-rs/commit/ed1032ee6c80e74fbac261b30a7b8af94672b7a1"
        },
        "date": 1792834150121,
        "tool": "pytest",
        "benches": [
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[1]",
            "value": 2145.645562512364,
            "unit": "iter/sec",
            "range": "stddev: 0.00001296602270740592",
            "extra": "mean: 466.0602000029712 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[64]",
            "value": 7247.668787342662,
            "unit": "iter/sec",
            "range": "stddev: 0.000006385461046284307",
            "extra": "mean: 137.97539999984565 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[4096]",
            "value": 7718.908237538203,
            "unit": "iter/sec",
            "range": "stddev: 0.000007653748883904221",
            "extra": "mean: 129.55200000135392 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[1]",
            "value": 3.7140654566212956,
            "unit": "iter/sec",
            "range": "stddev: 0.07759213554844176",
            "extra": "mean: 269.24673559999803 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[64]",
            "value": 453.97736378063416,
            "unit": "iter/sec",
            "range": "stddev: 0.00015944668832869408",
            "extra": "mean: 2.202753000000257 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[4096]",
            "value": 1342.0253632090864,
            "unit": "iter/sec",
            "range": "stddev: 0.00002909877488145935",
            "extra": "mean: 745.1423999981444 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[1]",
            "value": 20.710632071799733,
            "unit": "iter/sec",
            "range": "stddev: 0.0032833163116196646",
            "extra": "mean: 48.2843785999961 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[4]",
            "value": 21.940160782851667,
            "unit": "iter/sec",
            "range": "stddev: 0.0013944731913231878",
            "extra": "mean: 45.578517399999896 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[16]",
            "value": 22.41994008665611,
            "unit": "iter/sec",
            "range": "stddev: 0.0008002871001462965",
            "extra": "mean: 44.60315219999984 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_sequential",
            "value": 2967.653173936903,
            "unit": "iter/sec",
            "range": "stddev: 0.000014291394692427273",
            "extra": "mean: 336.9665999997551 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_shuffle",
            "value": 2806.0172233788503,
            "unit": "iter/sec",
            "range": "stddev: 0.000010014670291703367",
            "extra": "mean: 356.37699999426786 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[0]",
            "value": 7.701227906110641,
            "unit": "iter/sec",
            "range": "stddev: 0.0003617190972984932",
            "extra": "mean: 129.84942300000455 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[1]",
            "value": 7.4149953204187256,
            "unit": "iter/sec",
            "range": "stddev: 0.00019556839931993435",
            "extra": "mean: 134.8618517999995 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[4]",
            "value": 22.67582529947166,
            "unit": "iter/sec",
            "range": "stddev: 0.0001772319422753632",
            "extra": "mean: 44.0998282000038 msec\nrounds: 5"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "committer": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "distinct": true,
          "id": "9de80d366f960009bd131a5384d8a25fb8cc952b",
          "message": "fix(python): raise from len(loader) instead of guessing the sampler length\n\nlen(loader) with a Python sampler fell back to the dataset length whenever\nlen(sampler) failed, which lumped two cases together: a sampler without\n__len__ got a dataset-based count that can be wrong, and an exception\nraised by __len__ was silently dropped.\n\nPyDataloader keeps the user's sampler and __len__ now returns\nlen(sampler) batched, so a sampler without __len__ raises TypeError (as in\nPyTorch) and a raising __len__ propagates. SharedPySampler keeps the\nSampler::len default, which is right for the built-in samplers.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-10-24T10:31:57+01:00",
          "tree_id": "7f22cdc4aff076272bf7601b4bc4c271812d7194",
          "url": "https://github.com/AzHicham/dataloader-rs/commit/9de80d366f960009bd131a5384d8a25fb8cc952b"
        },
        "date": 1792834399888,
        "tool": "pytest",
        "benches": [
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[1]",
            "value": 1083.997209353034,
            "unit": "iter/sec",
            "range": "stddev: 0.000036843825070670096",
            "extra": "mean: 922.5116000038724 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[64]",
            "value": 4122.008143403099,
            "unit": "iter/sec",
            "range": "stddev: 0.000004307090342067196",
            "extra": "mean: 242.6002000021299 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[4096]",
            "value": 3960.3897657543625,
            "unit": "iter/sec",
            "range": "stddev: 0.000008706790700652151",
            "extra": "mean: 252.50039999775709 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[1]",
            "value": 2.209948377161719,
            "unit": "iter/sec",
            "range": "stddev: 0.13708556920912796",
            "extra": "mean: 452.4992575999988 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[64]",
            "value": 306.93654492092054,
            "unit": "iter/sec",
            "range": "stddev: 0.000227612448369285",
            "extra": "mean: 3.258002399999782 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[4096]",
            "value": 1175.0257213096822,
            "unit": "iter/sec",
            "range": "stddev: 0.00006123561997010297",
            "extra": "mean: 851.0452000024316 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[1]",
            "value": 21.010722044596495,
            "unit": "iter/sec",
            "range": "stddev: 0.0012071663959341645",
            "extra": "mean: 47.5947470000051 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[4]",
            "value": 20.96072062823305,
            "unit": "iter/sec",
            "range": "stddev: 0.003122921760456334",
            "extra": "mean: 47.708283400001505 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[16]",
            "value": 21.579333034262703,
            "unit": "iter/sec",
            "range": "stddev: 0.000774767726279038",
            "extra": "mean: 46.34063519999643 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_sequential",
            "value": 1671.8941222858896,
            "unit": "iter/sec",
            "range": "stddev: 0.000013819330301965854",
            "extra": "mean: 598.1240000011212 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_shuffle",
            "value": 1590.175008299149,
            "unit": "iter/sec",
            "range": "stddev: 0.000011630094336432961",
            "extra": "mean: 628.8616000006186 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[0]",
            "value": 5.899531690336757,
            "unit": "iter/sec",
            "range": "stddev: 0.00024861018136980824",
            "extra": "mean: 169.50497980000137 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[1]",
            "value": 5.73389070573582,
            "unit": "iter/sec",
            "range": "stddev: 0.00009446322060908208",
            "extra": "mean: 174.4016500000015 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[4]",
            "value": 21.615734009781725,
            "unit": "iter/sec",
            "range": "stddev: 0.0006779627883768222",
            "extra": "mean: 46.262597399999095 msec\nrounds: 5"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "committer": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "distinct": true,
          "id": "7e3a96e5c61bf4f18dca76dec22485aecb0f1b24",
          "message": "ci: update semantic-release plugins\n\nsemantic-release 25 uses commit-analyzer 13 / release-notes-generator 14,\nbuilt on conventional-changelog v8 APIs, while the conventionalcommits\npreset was still pinned at 7. Bump it to 10.4.1, and changelog 7.0.0,\ngit 11.0.1, exec 7.1.0 and backmerge 4.0.1. Their majors are the ESM\nswitch and a minimum semantic-release of 22 or 24.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-10-24T10:46:37+01:00",
          "tree_id": "651ffc27c187abb34ebaabf6442ff1d97fc6e7f9",
          "url": "https://github.com/AzHicham/dataloader-rs/commit/7e3a96e5c61bf4f18dca76dec22485aecb0f1b24"
        },
        "date": 1792835276271,
        "tool": "pytest",
        "benches": [
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[1]",
            "value": 1253.2217197372481,
            "unit": "iter/sec",
            "range": "stddev: 0.000016962742663515376",
            "extra": "mean: 797.9433999992125 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[64]",
            "value": 4422.234997649799,
            "unit": "iter/sec",
            "range": "stddev: 0.000011068991503263135",
            "extra": "mean: 226.12999999580552 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[4096]",
            "value": 4278.177359533162,
            "unit": "iter/sec",
            "range": "stddev: 0.000005809169933819145",
            "extra": "mean: 233.7444000005462 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[1]",
            "value": 2.1185093512483606,
            "unit": "iter/sec",
            "range": "stddev: 0.0847614796953957",
            "extra": "mean: 472.03001459999996 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[64]",
            "value": 281.74891922519856,
            "unit": "iter/sec",
            "range": "stddev: 0.0004517449804715792",
            "extra": "mean: 3.5492594000004374 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[4096]",
            "value": 1314.176840357957,
            "unit": "iter/sec",
            "range": "stddev: 0.000020291781402202027",
            "extra": "mean: 760.9326000050487 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[1]",
            "value": 20.416152730853856,
            "unit": "iter/sec",
            "range": "stddev: 0.0014247738830347161",
            "extra": "mean: 48.98082480000028 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[4]",
            "value": 20.796838434670615,
            "unit": "iter/sec",
            "range": "stddev: 0.003583374657366434",
            "extra": "mean: 48.08423180000716 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[16]",
            "value": 17.789032400483553,
            "unit": "iter/sec",
            "range": "stddev: 0.01174742391581746",
            "extra": "mean: 56.214412200003494 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_sequential",
            "value": 1693.5082072495443,
            "unit": "iter/sec",
            "range": "stddev: 0.00005390214796071581",
            "extra": "mean: 590.4901999997492 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_shuffle",
            "value": 1631.9885421430608,
            "unit": "iter/sec",
            "range": "stddev: 0.000029379933464742648",
            "extra": "mean: 612.7493999969147 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[0]",
            "value": 5.841272269755684,
            "unit": "iter/sec",
            "range": "stddev: 0.0009848931630806368",
            "extra": "mean: 171.1955809999978 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[1]",
            "value": 5.711126965021935,
            "unit": "iter/sec",
            "range": "stddev: 0.0005008460586866392",
            "extra": "mean: 175.0967901999985 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[4]",
            "value": 21.558423510960722,
            "unit": "iter/sec",
            "range": "stddev: 0.00043032850215460924",
            "extra": "mean: 46.38558100000125 msec\nrounds: 5"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "noreply@anthropic.com",
            "name": "Claude",
            "username": "claude"
          },
          "committer": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "distinct": true,
          "id": "23977015d3a0bbc0afc7833bc3fde07149797a81",
          "message": "fix: re-raise worker panics instead of silently ending the epoch\n\nA panic in Dataset::get or Collator::collate killed its worker thread; its\nbatch never arrived and, once the other workers drained the queue, the\nconsumer saw a closed channel and ended the epoch early with no error.\n\nWorkers now catch the panic, forward the payload, and stop. The consumer\nre-raises it with resume_unwind, matching num_workers(0) where the panic\nalready happens on the caller's thread. The Python iterator joins workers\nwith the GIL released before re-raising, so a panic cannot deadlock.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\nClaude-Session: https://claude.ai/code/session_017eJkQ4peEFnnwbBFmW44KN",
          "timestamp": "2026-10-24T10:51:02+01:00",
          "tree_id": "ca28965d39cc5c5f40bf7abfa1a3a4458f5b8780",
          "url": "https://github.com/AzHicham/dataloader-rs/commit/23977015d3a0bbc0afc7833bc3fde07149797a81"
        },
        "date": 1792835561334,
        "tool": "pytest",
        "benches": [
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[1]",
            "value": 2337.96281144031,
            "unit": "iter/sec",
            "range": "stddev: 0.000006530135814265543",
            "extra": "mean: 427.7227999978095 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[64]",
            "value": 7902.71442448235,
            "unit": "iter/sec",
            "range": "stddev: 0.000005216615152893073",
            "extra": "mean: 126.53879999788842 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[4096]",
            "value": 8334.805815637947,
            "unit": "iter/sec",
            "range": "stddev: 0.000013054511169678472",
            "extra": "mean: 119.9788000008084 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[1]",
            "value": 3.051203519218114,
            "unit": "iter/sec",
            "range": "stddev: 0.1470891687929574",
            "extra": "mean: 327.7395275999993 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[64]",
            "value": 476.66578006956325,
            "unit": "iter/sec",
            "range": "stddev: 0.0002758991424154427",
            "extra": "mean: 2.0979059999945093 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[4096]",
            "value": 1447.5466978502361,
            "unit": "iter/sec",
            "range": "stddev: 0.000022340358696025637",
            "extra": "mean: 690.8240000029764 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[1]",
            "value": 23.06186793473253,
            "unit": "iter/sec",
            "range": "stddev: 0.0011968133190660508",
            "extra": "mean: 43.36162200000899 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[4]",
            "value": 22.63836394861363,
            "unit": "iter/sec",
            "range": "stddev: 0.001027250343270253",
            "extra": "mean: 44.17280340001071 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[16]",
            "value": 23.240708681905264,
            "unit": "iter/sec",
            "range": "stddev: 0.0013910908133558158",
            "extra": "mean: 43.027947799998856 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_sequential",
            "value": 3065.773095969402,
            "unit": "iter/sec",
            "range": "stddev: 0.00001406164145770278",
            "extra": "mean: 326.1820000034277 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_shuffle",
            "value": 2913.0789672659766,
            "unit": "iter/sec",
            "range": "stddev: 0.00000848001861454054",
            "extra": "mean: 343.27939998775037 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[0]",
            "value": 8.020146235207811,
            "unit": "iter/sec",
            "range": "stddev: 0.0013175295363731614",
            "extra": "mean: 124.68600580000384 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[1]",
            "value": 7.771347907857378,
            "unit": "iter/sec",
            "range": "stddev: 0.001749184265633827",
            "extra": "mean: 128.67780619999394 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[4]",
            "value": 23.753662096153807,
            "unit": "iter/sec",
            "range": "stddev: 0.0010234547678651682",
            "extra": "mean: 42.098771799987844 msec\nrounds: 5"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "noreply@anthropic.com",
            "name": "Claude",
            "username": "claude"
          },
          "committer": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "distinct": true,
          "id": "7f7655a682d0a0c230761c3432d8ffe5bce07267",
          "message": "feat(python): add seed= for reproducible shuffling\n\nshuffle=True always seeded from OS entropy, so runs could not be\nreproduced. PyDataloader now takes seed=; with it, two loaders yield the\nsame sequence of epoch orders (each epoch still differs from the last).\nseed without shuffle=True is rejected rather than silently ignored.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\nClaude-Session: https://claude.ai/code/session_017eJkQ4peEFnnwbBFmW44KN",
          "timestamp": "2026-10-24T10:53:05+01:00",
          "tree_id": "5c3e48e6e30be81ec34c503c58c502dd23b40adc",
          "url": "https://github.com/AzHicham/dataloader-rs/commit/7f7655a682d0a0c230761c3432d8ffe5bce07267"
        },
        "date": 1792835656610,
        "tool": "pytest",
        "benches": [
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[1]",
            "value": 1491.4416603369923,
            "unit": "iter/sec",
            "range": "stddev: 0.000027058674796056375",
            "extra": "mean: 670.4921999926228 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[64]",
            "value": 5344.832562394076,
            "unit": "iter/sec",
            "range": "stddev: 0.00001290559200129262",
            "extra": "mean: 187.0966000012686 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[4096]",
            "value": 5357.83937638629,
            "unit": "iter/sec",
            "range": "stddev: 0.000015054652542268145",
            "extra": "mean: 186.64239999566234 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[1]",
            "value": 2.398435686520316,
            "unit": "iter/sec",
            "range": "stddev: 0.05965403187232724",
            "extra": "mean: 416.93842599999584 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[64]",
            "value": 248.01485192288854,
            "unit": "iter/sec",
            "range": "stddev: 0.0003783554203231752",
            "extra": "mean: 4.032016600001498 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[4096]",
            "value": 989.0963991116739,
            "unit": "iter/sec",
            "range": "stddev: 0.00004444587969006815",
            "extra": "mean: 1.0110238000038407 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[1]",
            "value": 10.330838320174,
            "unit": "iter/sec",
            "range": "stddev: 0.0005589038836095716",
            "extra": "mean: 96.79756559999646 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[4]",
            "value": 10.335034321512074,
            "unit": "iter/sec",
            "range": "stddev: 0.0008824441044982742",
            "extra": "mean: 96.7582660000005 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[16]",
            "value": 13.530492855859391,
            "unit": "iter/sec",
            "range": "stddev: 0.0009973319453967543",
            "extra": "mean: 73.90713780000624 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_sequential",
            "value": 2156.11757394519,
            "unit": "iter/sec",
            "range": "stddev: 0.000015482489940488938",
            "extra": "mean: 463.7966000018423 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_shuffle",
            "value": 2011.899986060479,
            "unit": "iter/sec",
            "range": "stddev: 0.000008210006872299558",
            "extra": "mean: 497.0425999943018 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[0]",
            "value": 5.415021998586426,
            "unit": "iter/sec",
            "range": "stddev: 0.00015245300944241916",
            "extra": "mean: 184.67145660000028 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[1]",
            "value": 5.230435015949939,
            "unit": "iter/sec",
            "range": "stddev: 0.000380334216934755",
            "extra": "mean: 191.1886863999939 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[4]",
            "value": 13.456255328675564,
            "unit": "iter/sec",
            "range": "stddev: 0.003360169283685084",
            "extra": "mean: 74.31488000000854 msec\nrounds: 5"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "noreply@anthropic.com",
            "name": "Claude",
            "username": "claude"
          },
          "committer": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "distinct": true,
          "id": "2613e2ad60e14e6c528d0a8ebccb90807a7c1e51",
          "message": "fix: re-raise the original Python exception type\n\nEvery error from __getitem__ or collate_fn reached Python as\nRuntimeError(str(e)), losing the exception type and traceback, so\n`except KeyError` and similar handlers never matched. A non-iterable\nsampler likewise became ValueError instead of TypeError.\n\nThese errors cross the core as boxed PyErr; into_py_err downcasts them\nback to the original exception and only wraps non-Python errors in\nRuntimeError.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\nClaude-Session: https://claude.ai/code/session_017eJkQ4peEFnnwbBFmW44KN",
          "timestamp": "2026-10-24T10:59:26+01:00",
          "tree_id": "3b2b92213cf7c257caf249e9886865bb4bc5c491",
          "url": "https://github.com/AzHicham/dataloader-rs/commit/2613e2ad60e14e6c528d0a8ebccb90807a7c1e51"
        },
        "date": 1792836038126,
        "tool": "pytest",
        "benches": [
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[1]",
            "value": 1188.4928223358202,
            "unit": "iter/sec",
            "range": "stddev: 0.000005684561603172961",
            "extra": "mean: 841.4017999996304 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[64]",
            "value": 4443.899326102888,
            "unit": "iter/sec",
            "range": "stddev: 0.000006292261779754531",
            "extra": "mean: 225.02760000122635 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[4096]",
            "value": 4385.9879964319825,
            "unit": "iter/sec",
            "range": "stddev: 0.000017449216998247172",
            "extra": "mean: 227.99879999979566 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[1]",
            "value": 1.8851243930416377,
            "unit": "iter/sec",
            "range": "stddev: 0.1562180970903964",
            "extra": "mean: 530.4689726000021 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[64]",
            "value": 284.4882551298651,
            "unit": "iter/sec",
            "range": "stddev: 0.00022265604605555087",
            "extra": "mean: 3.5150836000013896 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[4096]",
            "value": 1257.7227320002871,
            "unit": "iter/sec",
            "range": "stddev: 0.00005489005699579178",
            "extra": "mean: 795.0878000031025 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[1]",
            "value": 21.3690451448175,
            "unit": "iter/sec",
            "range": "stddev: 0.0010507453826862103",
            "extra": "mean: 46.79666279999992 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[4]",
            "value": 20.460939293465934,
            "unit": "iter/sec",
            "range": "stddev: 0.0026180639764398746",
            "extra": "mean: 48.87361159999841 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[16]",
            "value": 19.96654389930941,
            "unit": "iter/sec",
            "range": "stddev: 0.004715175093601906",
            "extra": "mean: 50.08378040000139 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_sequential",
            "value": 1766.4929497528271,
            "unit": "iter/sec",
            "range": "stddev: 0.000014729796620320628",
            "extra": "mean: 566.0933999990903 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_shuffle",
            "value": 1681.5398869607625,
            "unit": "iter/sec",
            "range": "stddev: 0.000011892683906444503",
            "extra": "mean: 594.6930000021666 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[0]",
            "value": 5.9028128892663325,
            "unit": "iter/sec",
            "range": "stddev: 0.00006748621701361205",
            "extra": "mean: 169.41075700000567 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[1]",
            "value": 5.737711116642107,
            "unit": "iter/sec",
            "range": "stddev: 0.00008482017313010154",
            "extra": "mean: 174.28552599999705 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[4]",
            "value": 21.69595595408535,
            "unit": "iter/sec",
            "range": "stddev: 0.00024333388458529193",
            "extra": "mean: 46.09153899999967 msec\nrounds: 5"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "committer": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "distinct": true,
          "id": "31b67746b1330b6043c98f8b863c01ba153ad4d3",
          "message": "test(python): expect ValueError for a wrong-length __getitems__\n\nNow that worker errors keep their Python type, the threaded path raises\nthe same ValueError as num_workers=0.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-10-24T11:05:33+01:00",
          "tree_id": "5c1b1651992f27605787adb582d854782c0b323f",
          "url": "https://github.com/AzHicham/dataloader-rs/commit/31b67746b1330b6043c98f8b863c01ba153ad4d3"
        },
        "date": 1792836402756,
        "tool": "pytest",
        "benches": [
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[1]",
            "value": 1511.2840020001063,
            "unit": "iter/sec",
            "range": "stddev: 0.000006303142985420071",
            "extra": "mean: 661.689000000365 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[64]",
            "value": 5532.485092701203,
            "unit": "iter/sec",
            "range": "stddev: 0.0000050079235519823",
            "extra": "mean: 180.75060000057874 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[4096]",
            "value": 5366.396057298874,
            "unit": "iter/sec",
            "range": "stddev: 0.000009733125325074586",
            "extra": "mean: 186.34479999661835 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[1]",
            "value": 2.7792257327683236,
            "unit": "iter/sec",
            "range": "stddev: 0.10611344650015354",
            "extra": "mean: 359.8124428000034 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[64]",
            "value": 422.3705700306463,
            "unit": "iter/sec",
            "range": "stddev: 0.00015631985406129066",
            "extra": "mean: 2.3675891999943133 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[4096]",
            "value": 1520.67479031795,
            "unit": "iter/sec",
            "range": "stddev: 0.00004226050788520292",
            "extra": "mean: 657.602799998358 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[64]",
            "value": 9642.067181674545,
            "unit": "iter/sec",
            "range": "stddev: 0.000010755135570926875",
            "extra": "mean: 103.71220000422454 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[4096]",
            "value": 9226.845691991775,
            "unit": "iter/sec",
            "range": "stddev: 0.000034624021066352255",
            "extra": "mean: 108.37940000101298 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[64]",
            "value": 342.1971755176774,
            "unit": "iter/sec",
            "range": "stddev: 0.0008800085264764995",
            "extra": "mean: 2.922291800004473 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[4096]",
            "value": 1997.6579458395677,
            "unit": "iter/sec",
            "range": "stddev: 0.0000071781088190084964",
            "extra": "mean: 500.58619999617804 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[1]",
            "value": 22.686800197574044,
            "unit": "iter/sec",
            "range": "stddev: 0.004085649649896452",
            "extra": "mean: 44.07849459999795 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[4]",
            "value": 23.572708785037673,
            "unit": "iter/sec",
            "range": "stddev: 0.0004611293001283028",
            "extra": "mean: 42.4219383999997 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[16]",
            "value": 23.422487173858936,
            "unit": "iter/sec",
            "range": "stddev: 0.0015334578091153364",
            "extra": "mean: 42.69401419999781 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_sequential",
            "value": 2251.769440421137,
            "unit": "iter/sec",
            "range": "stddev: 0.000013479190374888711",
            "extra": "mean: 444.09520000101566 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_shuffle",
            "value": 2115.479811979133,
            "unit": "iter/sec",
            "range": "stddev: 0.000011641411923928562",
            "extra": "mean: 472.7059999993344 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[0]",
            "value": 6.723624461745356,
            "unit": "iter/sec",
            "range": "stddev: 0.00007690253432272675",
            "extra": "mean: 148.72930599999847 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[1]",
            "value": 6.562579104508258,
            "unit": "iter/sec",
            "range": "stddev: 0.00003788160480362426",
            "extra": "mean: 152.37911559999873 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[4]",
            "value": 24.19187161725979,
            "unit": "iter/sec",
            "range": "stddev: 0.000228866157499871",
            "extra": "mean: 41.336198199999785 msec\nrounds: 5"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "committer": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "distinct": true,
          "id": "37a0c7de5173a2148ce040d31cfa858d13d3c6c0",
          "message": "refactor(python): leave no silent path from sampler errors to an empty epoch\n\nPySampler still implemented Sampler, and its Python branch turned any\nexception into an empty Vec (unwrap_or_default); only a comment kept\ncallers on SharedPySampler, which records the error. Drop that impl and\nlet SharedPySampler::indices handle every variant itself.\n\nTests: a negative index raises OverflowError, and a loader recovers after\na failed epoch with num_workers=2 as well as 0.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-10-24T12:48:17+01:00",
          "tree_id": "c1e52f0e6d0093f3324ca74a3eef99cf13cf666f",
          "url": "https://github.com/AzHicham/dataloader-rs/commit/37a0c7de5173a2148ce040d31cfa858d13d3c6c0"
        },
        "date": 1792842551865,
        "tool": "pytest",
        "benches": [
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[1]",
            "value": 2265.4756909688163,
            "unit": "iter/sec",
            "range": "stddev: 0.000006633395382808782",
            "extra": "mean: 441.4084000046614 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[64]",
            "value": 7647.282843841225,
            "unit": "iter/sec",
            "range": "stddev: 0.00000814602322543722",
            "extra": "mean: 130.76540000156456 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[4096]",
            "value": 8592.246357279133,
            "unit": "iter/sec",
            "range": "stddev: 0.000002287900018083654",
            "extra": "mean: 116.38399999469584 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[1]",
            "value": 3.646816473268095,
            "unit": "iter/sec",
            "range": "stddev: 0.059141125864532046",
            "extra": "mean: 274.21176999999943 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[64]",
            "value": 510.6693117968481,
            "unit": "iter/sec",
            "range": "stddev: 0.00020447215242286958",
            "extra": "mean: 1.958214400002589 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[4096]",
            "value": 1385.0826049400587,
            "unit": "iter/sec",
            "range": "stddev: 0.000036880907327091436",
            "extra": "mean: 721.9786000007389 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[64]",
            "value": 13107.362405332578,
            "unit": "iter/sec",
            "range": "stddev: 0.000010101933900399847",
            "extra": "mean: 76.29300000076 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[4096]",
            "value": 12959.377534877753,
            "unit": "iter/sec",
            "range": "stddev: 0.00004863353611993628",
            "extra": "mean: 77.16420000178914 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[64]",
            "value": 512.8093099099833,
            "unit": "iter/sec",
            "range": "stddev: 0.0001664708372351884",
            "extra": "mean: 1.9500425999979143 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[4096]",
            "value": 1564.0728707790176,
            "unit": "iter/sec",
            "range": "stddev: 0.000035384075060437235",
            "extra": "mean: 639.3564000006791 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[1]",
            "value": 22.577588956885364,
            "unit": "iter/sec",
            "range": "stddev: 0.0004927842154251092",
            "extra": "mean: 44.29170900000088 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[4]",
            "value": 22.366240532525207,
            "unit": "iter/sec",
            "range": "stddev: 0.003843738582329698",
            "extra": "mean: 44.710240800003476 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[16]",
            "value": 22.99877991012659,
            "unit": "iter/sec",
            "range": "stddev: 0.0001710506497287095",
            "extra": "mean: 43.480567399998904 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_sequential",
            "value": 3089.053075495016,
            "unit": "iter/sec",
            "range": "stddev: 0.000007367974795637294",
            "extra": "mean: 323.7237999996978 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_shuffle",
            "value": 2879.8890436558668,
            "unit": "iter/sec",
            "range": "stddev: 0.000010660334461265957",
            "extra": "mean: 347.2355999974752 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[0]",
            "value": 7.457591796455822,
            "unit": "iter/sec",
            "range": "stddev: 0.009987156903573371",
            "extra": "mean: 134.09154419999822 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[1]",
            "value": 7.532214074442051,
            "unit": "iter/sec",
            "range": "stddev: 0.0012678434242006974",
            "extra": "mean: 132.76308800000152 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[4]",
            "value": 17.202835526866597,
            "unit": "iter/sec",
            "range": "stddev: 0.002347159357616896",
            "extra": "mean: 58.12995179999518 msec\nrounds: 5"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "committer": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "distinct": true,
          "id": "bd3cd1d56260fc3ee511491348c07133560e7edd",
          "message": "docs(bench): re-measure the real-world workloads on dev\n\nThe recorded numbers came from a build that included the unmerged\nsingle-pool and async work. Re-run both benchmarks on dev (i9-13900H,\nCPython 3.13 GIL, torch 2.14.1, 4 workers) and update the conclusions:\narray samples are about 7x torch, 4 threads now beat w=0 by 1.5-1.8x,\nremote is capped by workers in both loaders, and torch keeps its 1.6x on\nGIL-bound Python. The glibc allocator effect on num_workers=0 (4.2x)\nreproduces. List the new benchmarks in the README.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-10-24T19:49:53+01:00",
          "tree_id": "44631d6e44fba9654175f55394aeede728beaf93",
          "url": "https://github.com/AzHicham/dataloader-rs/commit/bd3cd1d56260fc3ee511491348c07133560e7edd"
        },
        "date": 1792867883778,
        "tool": "pytest",
        "benches": [
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[1]",
            "value": 1197.4206601106325,
            "unit": "iter/sec",
            "range": "stddev: 0.000015991343752023862",
            "extra": "mean: 835.1283999957104 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[64]",
            "value": 4409.038882474806,
            "unit": "iter/sec",
            "range": "stddev: 0.000005516552475035636",
            "extra": "mean: 226.80679999780295 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[4096]",
            "value": 4360.539904451345,
            "unit": "iter/sec",
            "range": "stddev: 0.000016961357608387007",
            "extra": "mean: 229.3294000082824 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[1]",
            "value": 2.2805899975540167,
            "unit": "iter/sec",
            "range": "stddev: 0.11738078945865639",
            "extra": "mean: 438.48302460000355 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[64]",
            "value": 306.8407255459503,
            "unit": "iter/sec",
            "range": "stddev: 0.00019535422284773865",
            "extra": "mean: 3.2590197999979864 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[4096]",
            "value": 1243.041762986865,
            "unit": "iter/sec",
            "range": "stddev: 0.00002382528293914392",
            "extra": "mean: 804.4781999899442 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[64]",
            "value": 7874.350563417344,
            "unit": "iter/sec",
            "range": "stddev: 0.000002898724508603318",
            "extra": "mean: 126.99459999225836 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[4096]",
            "value": 7277.19414652138,
            "unit": "iter/sec",
            "range": "stddev: 0.000036473079470855835",
            "extra": "mean: 137.4156000053972 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[64]",
            "value": 288.3161494981679,
            "unit": "iter/sec",
            "range": "stddev: 0.00042573111019756987",
            "extra": "mean: 3.4684148000053483 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[4096]",
            "value": 1532.803841578061,
            "unit": "iter/sec",
            "range": "stddev: 0.000041410506556000954",
            "extra": "mean: 652.3991999983991 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[1]",
            "value": 21.02493302234258,
            "unit": "iter/sec",
            "range": "stddev: 0.002244376755203165",
            "extra": "mean: 47.56257720000008 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[4]",
            "value": 20.888188239639106,
            "unit": "iter/sec",
            "range": "stddev: 0.003110687722214218",
            "extra": "mean: 47.87394620000214 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[16]",
            "value": 17.051220570702707,
            "unit": "iter/sec",
            "range": "stddev: 0.011542699191186662",
            "extra": "mean: 58.646827999996276 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_local_files[0]",
            "value": 21.23449848697106,
            "unit": "iter/sec",
            "range": "stddev: 0.00923997742728291",
            "extra": "mean: 47.09317719999717 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_local_files[4]",
            "value": 33.12432634228305,
            "unit": "iter/sec",
            "range": "stddev: 0.005755459552607491",
            "extra": "mean: 30.18929320001007 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_image_augment[0]",
            "value": 32.50534251308544,
            "unit": "iter/sec",
            "range": "stddev: 0.0038370596296508244",
            "extra": "mean: 30.764173599999367 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_image_augment[4]",
            "value": 62.63510156526057,
            "unit": "iter/sec",
            "range": "stddev: 0.0014573048150562685",
            "extra": "mean: 15.965488599999844 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_remote_threads",
            "value": 3.08719537281036,
            "unit": "iter/sec",
            "range": "stddev: 0.0010618484912737912",
            "extra": "mean: 323.9185989999953 msec\nrounds: 3"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_sequential",
            "value": 1748.4327049045608,
            "unit": "iter/sec",
            "range": "stddev: 0.000016504735537146462",
            "extra": "mean: 571.9408000061321 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_shuffle",
            "value": 1693.072388000728,
            "unit": "iter/sec",
            "range": "stddev: 0.000012034064384190173",
            "extra": "mean: 590.6421999952727 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[0]",
            "value": 5.896919024923109,
            "unit": "iter/sec",
            "range": "stddev: 0.00004002658070058202",
            "extra": "mean: 169.5800800000029 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[1]",
            "value": 5.675407563900103,
            "unit": "iter/sec",
            "range": "stddev: 0.001780189921332664",
            "extra": "mean: 176.1987996000073 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[4]",
            "value": 14.60266184855151,
            "unit": "iter/sec",
            "range": "stddev: 0.0005779890050053166",
            "extra": "mean: 68.4806653999999 msec\nrounds: 5"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "committer": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "distinct": true,
          "id": "fec83049242b4c80679dd7353f2e3d6e0ff11b83",
          "message": "docs: restructure the README\n\nBadges (docs.rs, MSRV), what the library offers, contents, Rust and\nPython quick starts, a concept map linking the module guides, every\nbuilder setting with rules of thumb, feature flags, a performance summary\nwith the benchmark dashboards, a documentation index, project layout,\nbuild and test commands, and the MSRV.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-10-24T20:31:25+01:00",
          "tree_id": "31dd5c55675ad5971245446ebf7a704eb7ec1175",
          "url": "https://github.com/AzHicham/dataloader-rs/commit/fec83049242b4c80679dd7353f2e3d6e0ff11b83"
        },
        "date": 1792870355375,
        "tool": "pytest",
        "benches": [
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[1]",
            "value": 1205.8406095745659,
            "unit": "iter/sec",
            "range": "stddev: 0.000013691283625834615",
            "extra": "mean: 829.2970000013611 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[64]",
            "value": 4399.894050595268,
            "unit": "iter/sec",
            "range": "stddev: 0.000005229011779159528",
            "extra": "mean: 227.27819999772692 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[4096]",
            "value": 4395.55416079674,
            "unit": "iter/sec",
            "range": "stddev: 0.000020559393829939144",
            "extra": "mean: 227.50259999497757 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[1]",
            "value": 2.216105227125948,
            "unit": "iter/sec",
            "range": "stddev: 0.13035208676611407",
            "extra": "mean: 451.24211059999766 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[64]",
            "value": 267.14476318249257,
            "unit": "iter/sec",
            "range": "stddev: 0.00020396533202534788",
            "extra": "mean: 3.74328880000121 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[4096]",
            "value": 1253.0445850805695,
            "unit": "iter/sec",
            "range": "stddev: 0.000055433687706754034",
            "extra": "mean: 798.0562000000191 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[64]",
            "value": 7474.958887478292,
            "unit": "iter/sec",
            "range": "stddev: 0.000017260819295663943",
            "extra": "mean: 133.78000000443535 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[4096]",
            "value": 7645.938018474557,
            "unit": "iter/sec",
            "range": "stddev: 0.00001558705688998592",
            "extra": "mean: 130.78840000844139 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[64]",
            "value": 256.9559121724487,
            "unit": "iter/sec",
            "range": "stddev: 0.00031188307263139184",
            "extra": "mean: 3.8917182000034245 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[4096]",
            "value": 1623.6270203688114,
            "unit": "iter/sec",
            "range": "stddev: 0.00005508639635148411",
            "extra": "mean: 615.9050000121624 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[1]",
            "value": 20.858167415096442,
            "unit": "iter/sec",
            "range": "stddev: 0.0006065385644283851",
            "extra": "mean: 47.942850399994086 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[4]",
            "value": 21.41172248297048,
            "unit": "iter/sec",
            "range": "stddev: 0.0006447954184516849",
            "extra": "mean: 46.703388800005996 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_prefetch_depth[16]",
            "value": 20.810018828737114,
            "unit": "iter/sec",
            "range": "stddev: 0.0030944576023589935",
            "extra": "mean: 48.053776800003334 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_local_files[0]",
            "value": 23.254907120274492,
            "unit": "iter/sec",
            "range": "stddev: 0.00913162012922195",
            "extra": "mean: 43.00167679999731 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_local_files[4]",
            "value": 41.88400030098691,
            "unit": "iter/sec",
            "range": "stddev: 0.003991842833969209",
            "extra": "mean: 23.875465400004714 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_image_augment[0]",
            "value": 34.94008627741683,
            "unit": "iter/sec",
            "range": "stddev: 0.0029797120779127646",
            "extra": "mean: 28.620421599998735 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_image_augment[4]",
            "value": 60.75040799367668,
            "unit": "iter/sec",
            "range": "stddev: 0.004431014746931929",
            "extra": "mean: 16.460794799996847 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_remote_threads",
            "value": 3.0890868554227606,
            "unit": "iter/sec",
            "range": "stddev: 0.00013501086935697177",
            "extra": "mean: 323.72025999998755 msec\nrounds: 3"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_sequential",
            "value": 1763.2803220917956,
            "unit": "iter/sec",
            "range": "stddev: 0.000013423929845499988",
            "extra": "mean: 567.1247999941897 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_shuffle",
            "value": 1682.9576971437084,
            "unit": "iter/sec",
            "range": "stddev: 0.000013818509028288352",
            "extra": "mean: 594.1920000111622 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[0]",
            "value": 5.903012505741235,
            "unit": "iter/sec",
            "range": "stddev: 0.00005031658185400116",
            "extra": "mean: 169.4050281999921 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[1]",
            "value": 5.6763078672541285,
            "unit": "iter/sec",
            "range": "stddev: 0.0010101161084357846",
            "extra": "mean: 176.17085319999433 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[4]",
            "value": 21.68015682627424,
            "unit": "iter/sec",
            "range": "stddev: 0.0005212593063119116",
            "extra": "mean: 46.125127600004134 msec\nrounds: 5"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "committer": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "distinct": true,
          "id": "ebe5c6eba38e193535521ab11d91b01c9929ce80",
          "message": "docs: rewrite BENCH.md from a run calibrated for 4-vCPU runners\n\nOne reference run on 4 pinned performance cores, the size of the\nGitHub-hosted runners: the Rust suites, the Python guards and the\ncomparison with torch on CPython 3.13, 3.14t and 3.15t, throughput and\nfirst-batch latency. The document now says what each benchmark answers,\nhow a number is produced, how to choose the settings, and which\nbottlenecks remain (glibc malloc on array samples, the per-batch cost of\nthe Python parallel path).\n\nWith torch collating its own batches, array samples are at parity to\n1.6×, not ≈ 7×: the README and the Python README now quote the fair\nnumbers (≈ 5× on loader overhead, ≈ 3× on network-bound datasets,\nfirst batches in milliseconds). bench/ and benches/ READMEs describe the\ncurrent suites.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-10-24T22:02:05+01:00",
          "tree_id": "9ee9f9df3c002c10fc9bdda83148e9621380f7a2",
          "url": "https://github.com/AzHicham/dataloader-rs/commit/ebe5c6eba38e193535521ab11d91b01c9929ce80"
        },
        "date": 1792875808636,
        "tool": "pytest",
        "benches": [
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[1]",
            "value": 1219.4440847077594,
            "unit": "iter/sec",
            "range": "stddev: 0.000028156879744019552",
            "extra": "mean: 820.0458000004573 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[64]",
            "value": 5205.7575678732865,
            "unit": "iter/sec",
            "range": "stddev: 0.000004155606037026389",
            "extra": "mean: 192.0949999998811 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[4096]",
            "value": 5465.872730362447,
            "unit": "iter/sec",
            "range": "stddev: 0.000022604858107054854",
            "extra": "mean: 182.95340000236138 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[1]",
            "value": 2.03189085863079,
            "unit": "iter/sec",
            "range": "stddev: 0.17860087353944143",
            "extra": "mean: 492.15241840000203 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[64]",
            "value": 340.535848141168,
            "unit": "iter/sec",
            "range": "stddev: 0.0005515669438352197",
            "extra": "mean: 2.9365483999953312 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[4096]",
            "value": 995.9383641628373,
            "unit": "iter/sec",
            "range": "stddev: 0.00004969122239416237",
            "extra": "mean: 1.0040782000004356 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[64]",
            "value": 8246.63372428219,
            "unit": "iter/sec",
            "range": "stddev: 0.000008272461049293364",
            "extra": "mean: 121.26159999752417 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[4096]",
            "value": 10421.83415948815,
            "unit": "iter/sec",
            "range": "stddev: 0.0000019598033767997607",
            "extra": "mean: 95.95239999953264 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[64]",
            "value": 347.1462357683962,
            "unit": "iter/sec",
            "range": "stddev: 0.00013052586540439852",
            "extra": "mean: 2.8806303999999727 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[4096]",
            "value": 1135.9575315435893,
            "unit": "iter/sec",
            "range": "stddev: 0.000057509850657279095",
            "extra": "mean: 880.3146000019524 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[0-1]",
            "value": 43.184549418094335,
            "unit": "iter/sec",
            "range": "stddev: 0.00014819186655786216",
            "extra": "mean: 23.15643009999775 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[1-1]",
            "value": 41.69911135524328,
            "unit": "iter/sec",
            "range": "stddev: 0.00013925496348180617",
            "extra": "mean: 23.981326399999148 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[0-4]",
            "value": 85.37476563882778,
            "unit": "iter/sec",
            "range": "stddev: 0.0004936973088005321",
            "extra": "mean: 11.713062899995919 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[1-4]",
            "value": 85.17241443333825,
            "unit": "iter/sec",
            "range": "stddev: 0.0003192736602611405",
            "extra": "mean: 11.740890600003695 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_sequential",
            "value": 6.330417757726263,
            "unit": "iter/sec",
            "range": "stddev: 0.00007661369116204389",
            "extra": "mean: 157.96745780000094 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[1]",
            "value": 13.952001932296547,
            "unit": "iter/sec",
            "range": "stddev: 0.0001748658209709446",
            "extra": "mean: 71.67430199999956 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[2]",
            "value": 13.93110543993095,
            "unit": "iter/sec",
            "range": "stddev: 0.00010122017646123305",
            "extra": "mean: 71.78181260000258 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[4]",
            "value": 13.924898405403685,
            "unit": "iter/sec",
            "range": "stddev: 0.00020816566741557762",
            "extra": "mean: 71.81380939999826 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_local_files[0]",
            "value": 16.48526060597371,
            "unit": "iter/sec",
            "range": "stddev: 0.010953542607226632",
            "extra": "mean: 60.66024819999711 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_local_files[4]",
            "value": 29.357735937508576,
            "unit": "iter/sec",
            "range": "stddev: 0.005536855280630447",
            "extra": "mean: 34.062572200002705 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_image_augment[0]",
            "value": 24.193014072672856,
            "unit": "iter/sec",
            "range": "stddev: 0.004211735820717396",
            "extra": "mean: 41.33424620000312 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_image_augment[4]",
            "value": 47.34925292869279,
            "unit": "iter/sec",
            "range": "stddev: 0.0028494148176815355",
            "extra": "mean: 21.1196574000013 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_remote_threads",
            "value": 3.0939657860332335,
            "unit": "iter/sec",
            "range": "stddev: 0.0002009777538529987",
            "extra": "mean: 323.2097796666646 msec\nrounds: 3"
          },
          {
            "name": "bench/test_bench_real_world.py::test_remote_items_in_parallel",
            "value": 23.267906952106134,
            "unit": "iter/sec",
            "range": "stddev: 0.00006474256956584639",
            "extra": "mean: 42.977651666665416 msec\nrounds: 3"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_sequential",
            "value": 2023.3944870443072,
            "unit": "iter/sec",
            "range": "stddev: 0.00002839757744625192",
            "extra": "mean: 494.2190000036817 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_shuffle",
            "value": 1910.4700252961886,
            "unit": "iter/sec",
            "range": "stddev: 0.000022643662192626904",
            "extra": "mean: 523.4314000006179 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[0]",
            "value": 5.39097265843566,
            "unit": "iter/sec",
            "range": "stddev: 0.00015698106101646507",
            "extra": "mean: 185.49528320000377 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[1]",
            "value": 5.2182230183105895,
            "unit": "iter/sec",
            "range": "stddev: 0.000387815843923289",
            "extra": "mean: 191.63611760000094 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[2]",
            "value": 10.334746212334496,
            "unit": "iter/sec",
            "range": "stddev: 0.0006238972319852321",
            "extra": "mean: 96.76096340000129 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[4]",
            "value": 13.431055075483098,
            "unit": "iter/sec",
            "range": "stddev: 0.0005446212835817146",
            "extra": "mean: 74.45431460000407 msec\nrounds: 5"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "committer": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "distinct": true,
          "id": "77877b7574bcb3f93d54fcdfe77f99897a9d0783",
          "message": "docs: say plainly when PyTorch is faster, and why\n\nThe workers are threads in one process. On regular CPython only one\nthread runs Python code at a time, so a dataset whose __getitem__ is\npure Python gets no faster with more workers, while PyTorch's worker\nprocesses each run their own interpreter (2.4-2.6x faster in the\nbenchmarks); on free-threaded builds, threads that share one dict or\nlist contend on its reference count (2.5-2.9x). The README, the Python\nREADME (the PyPI page) and BENCH.md's summary now say so up front, with\nwhat to do about it: work that releases the GIL, free-threaded CPython,\nper-thread tables.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-10-25T11:48:16+01:00",
          "tree_id": "114d4382390fadfb6a7cd6fe3360cf0ca6a9ebe7",
          "url": "https://github.com/AzHicham/dataloader-rs/commit/77877b7574bcb3f93d54fcdfe77f99897a9d0783"
        },
        "date": 1792925363349,
        "tool": "pytest",
        "benches": [
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[1]",
            "value": 1918.4784777163745,
            "unit": "iter/sec",
            "range": "stddev: 0.000006087600739007566",
            "extra": "mean: 521.246400006703 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[64]",
            "value": 7607.802562051995,
            "unit": "iter/sec",
            "range": "stddev: 0.000008419180930500754",
            "extra": "mean: 131.44400000442147 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[4096]",
            "value": 7902.452130962009,
            "unit": "iter/sec",
            "range": "stddev: 0.00001273073460966303",
            "extra": "mean: 126.54299999894647 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[1]",
            "value": 1048.0299552128695,
            "unit": "iter/sec",
            "range": "stddev: 0.00003791395091592563",
            "extra": "mean: 954.1711999986546 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[64]",
            "value": 4346.563693614321,
            "unit": "iter/sec",
            "range": "stddev: 0.000005739499911227113",
            "extra": "mean: 230.06680000321467 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[4096]",
            "value": 4267.201944468536,
            "unit": "iter/sec",
            "range": "stddev: 0.00005817016540289504",
            "extra": "mean: 234.3456000005517 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[64]",
            "value": 13605.294091126014,
            "unit": "iter/sec",
            "range": "stddev: 0.00000221408552209478",
            "extra": "mean: 73.50080000492198 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[4096]",
            "value": 13994.234375012946,
            "unit": "iter/sec",
            "range": "stddev: 0.00002189544854077277",
            "extra": "mean: 71.45800000216695 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[64]",
            "value": 16328.0234582648,
            "unit": "iter/sec",
            "range": "stddev: 0.000006049728446275095",
            "extra": "mean: 61.244400006899006 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[4096]",
            "value": 8751.632179199305,
            "unit": "iter/sec",
            "range": "stddev: 0.000024456548354736677",
            "extra": "mean: 114.26440000263938 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[0-1]",
            "value": 63.765694841763796,
            "unit": "iter/sec",
            "range": "stddev: 0.00026816052571728533",
            "extra": "mean: 15.682413600001155 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[1-1]",
            "value": 64.44264736814245,
            "unit": "iter/sec",
            "range": "stddev: 0.00020458078810393432",
            "extra": "mean: 15.517674099999113 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[0-4]",
            "value": 186.50676521575903,
            "unit": "iter/sec",
            "range": "stddev: 0.00019570233631067044",
            "extra": "mean: 5.361735800002521 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[1-4]",
            "value": 179.67781396197418,
            "unit": "iter/sec",
            "range": "stddev: 0.00037837822158250957",
            "extra": "mean: 5.565517400003728 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_sequential",
            "value": 7.628487821870863,
            "unit": "iter/sec",
            "range": "stddev: 0.00960318024104815",
            "extra": "mean: 131.08757899999546 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[1]",
            "value": 14.3761936948972,
            "unit": "iter/sec",
            "range": "stddev: 0.0005764081615915019",
            "extra": "mean: 69.55944119999913 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[2]",
            "value": 14.464526623559232,
            "unit": "iter/sec",
            "range": "stddev: 0.00017228745712827192",
            "extra": "mean: 69.13465100000167 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[4]",
            "value": 14.514872395474786,
            "unit": "iter/sec",
            "range": "stddev: 0.0000302799248269839",
            "extra": "mean: 68.89485300000047 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_local_files[0]",
            "value": 60.41010268109403,
            "unit": "iter/sec",
            "range": "stddev: 0.0001685406906075307",
            "extra": "mean: 16.553522600003134 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_local_files[4]",
            "value": 128.34954777440012,
            "unit": "iter/sec",
            "range": "stddev: 0.000415571799341659",
            "extra": "mean: 7.791223400005265 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_image_augment[0]",
            "value": 56.100690956324975,
            "unit": "iter/sec",
            "range": "stddev: 0.00018065218307141277",
            "extra": "mean: 17.82509239999399 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_image_augment[4]",
            "value": 107.36408083138875,
            "unit": "iter/sec",
            "range": "stddev: 0.0002759392166210761",
            "extra": "mean: 9.314102000001867 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_remote_threads",
            "value": 3.0965966223117025,
            "unit": "iter/sec",
            "range": "stddev: 0.00009535983917510723",
            "extra": "mean: 322.9351839999974 msec\nrounds: 3"
          },
          {
            "name": "bench/test_bench_real_world.py::test_remote_items_in_parallel",
            "value": 24.644187224848032,
            "unit": "iter/sec",
            "range": "stddev: 0.000022209967925169814",
            "extra": "mean: 40.57751999999937 msec\nrounds: 3"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_sequential",
            "value": 2258.2743171106354,
            "unit": "iter/sec",
            "range": "stddev: 0.0002615375849761435",
            "extra": "mean: 442.8159999974923 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_shuffle",
            "value": 2903.114926245356,
            "unit": "iter/sec",
            "range": "stddev: 0.000013170325155924164",
            "extra": "mean: 344.45759999357506 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[0]",
            "value": 7.844073363541147,
            "unit": "iter/sec",
            "range": "stddev: 0.002221099537280744",
            "extra": "mean: 127.48478419999856 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[1]",
            "value": 7.908003500234048,
            "unit": "iter/sec",
            "range": "stddev: 0.002587306684079764",
            "extra": "mean: 126.45416760000217 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[2]",
            "value": 15.362165541305124,
            "unit": "iter/sec",
            "range": "stddev: 0.0006635015095875616",
            "extra": "mean: 65.09498920000851 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[4]",
            "value": 22.736676720114346,
            "unit": "iter/sec",
            "range": "stddev: 0.0005244932762982666",
            "extra": "mean: 43.98180139999681 msec\nrounds: 5"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "committer": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "distinct": false,
          "id": "b574f4b90d233a58bb8882eaefba89b259a8cb26",
          "message": "build: target x86-64-v3 for Linux x86-64\n\n`+avx2,+fma` already made the Linux x86-64 wheels require AVX2, without\nsaying so. They now target the whole x86-64-v3 level (AVX2, FMA, BMI1/2,\nLZCNT, MOVBE, F16C: Intel Haswell 2013+, AMD Zen 2017+), and the Python\nREADME states the requirement next to the wheel table. pip still\ninstalls the wheel on older CPUs, where the import crashes (SIGILL).\n\nThe other entries did nothing: `+neon` is the aarch64 baseline,\naarch64-apple-darwin already targets the Apple M1 (lse, rdm, crc, rcpc,\nfp16, dotprod and more), and x86_64-apple-darwin is not built.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-10-25T15:37:43+01:00",
          "tree_id": "062e977bf2b5615b979124c69deb16db9f2fe266",
          "url": "https://github.com/AzHicham/dataloader-rs/commit/b574f4b90d233a58bb8882eaefba89b259a8cb26"
        },
        "date": 1792939788580,
        "tool": "pytest",
        "benches": [
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[1]",
            "value": 1851.0538419724903,
            "unit": "iter/sec",
            "range": "stddev: 0.000006528901144727976",
            "extra": "mean: 540.2328000002399 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[64]",
            "value": 7475.886528110779,
            "unit": "iter/sec",
            "range": "stddev: 0.000004323668154176732",
            "extra": "mean: 133.76339999808806 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[4096]",
            "value": 7585.86056263689,
            "unit": "iter/sec",
            "range": "stddev: 0.000017946355626087623",
            "extra": "mean: 131.82420000248385 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[1]",
            "value": 1052.683437453876,
            "unit": "iter/sec",
            "range": "stddev: 0.000025035911743078425",
            "extra": "mean: 949.953200003506 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[64]",
            "value": 4406.9637077815205,
            "unit": "iter/sec",
            "range": "stddev: 0.000002288371978421689",
            "extra": "mean: 226.9135999995342 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[4096]",
            "value": 4945.8919420810735,
            "unit": "iter/sec",
            "range": "stddev: 0.00003531703327587216",
            "extra": "mean: 202.18800000293413 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[64]",
            "value": 13679.516292504928,
            "unit": "iter/sec",
            "range": "stddev: 6.327175481889082e-7",
            "extra": "mean: 73.10199999892575 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[4096]",
            "value": 14093.876492792633,
            "unit": "iter/sec",
            "range": "stddev: 0.00001716591107147571",
            "extra": "mean: 70.95279999873583 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[64]",
            "value": 16545.6079681852,
            "unit": "iter/sec",
            "range": "stddev: 0.000007153319436427528",
            "extra": "mean: 60.43900000065605 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[4096]",
            "value": 9172.124080152635,
            "unit": "iter/sec",
            "range": "stddev: 0.00001551579395535413",
            "extra": "mean: 109.02600000406437 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[0-1]",
            "value": 61.26574076937652,
            "unit": "iter/sec",
            "range": "stddev: 0.00004976553828393481",
            "extra": "mean: 16.322335899998563 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[1-1]",
            "value": 61.1326035005268,
            "unit": "iter/sec",
            "range": "stddev: 0.00004230904437629743",
            "extra": "mean: 16.357883399999196 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[0-4]",
            "value": 184.8228468393069,
            "unit": "iter/sec",
            "range": "stddev: 0.000017320530835911242",
            "extra": "mean: 5.41058649999826 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[1-4]",
            "value": 174.62195089771953,
            "unit": "iter/sec",
            "range": "stddev: 0.00040959953161875295",
            "extra": "mean: 5.726656900000648 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_sequential",
            "value": 7.662257015789079,
            "unit": "iter/sec",
            "range": "stddev: 0.00013559912855924035",
            "extra": "mean: 130.5098481999977 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[1]",
            "value": 14.441853540616165,
            "unit": "iter/sec",
            "range": "stddev: 0.00004970765257196162",
            "extra": "mean: 69.24318940000376 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[2]",
            "value": 14.397173459371585,
            "unit": "iter/sec",
            "range": "stddev: 0.0005477773542311877",
            "extra": "mean: 69.45807820000027 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[4]",
            "value": 14.438897247935177,
            "unit": "iter/sec",
            "range": "stddev: 0.00003171041170193845",
            "extra": "mean: 69.25736660000155 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_local_files[0]",
            "value": 58.45568702929947,
            "unit": "iter/sec",
            "range": "stddev: 0.0000393094687625091",
            "extra": "mean: 17.10697539999444 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_local_files[4]",
            "value": 131.86814114234718,
            "unit": "iter/sec",
            "range": "stddev: 0.0001904027321066586",
            "extra": "mean: 7.583332800001585 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_image_augment[0]",
            "value": 56.70390154823942,
            "unit": "iter/sec",
            "range": "stddev: 0.00028702164325285624",
            "extra": "mean: 17.635470799999098 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_image_augment[4]",
            "value": 108.63635797741753,
            "unit": "iter/sec",
            "range": "stddev: 0.0005085560501459701",
            "extra": "mean: 9.205021399998259 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_remote_threads",
            "value": 3.0969707404986444,
            "unit": "iter/sec",
            "range": "stddev: 0.0004502255548800043",
            "extra": "mean: 322.8961730000037 msec\nrounds: 3"
          },
          {
            "name": "bench/test_bench_real_world.py::test_remote_items_in_parallel",
            "value": 23.882007788096516,
            "unit": "iter/sec",
            "range": "stddev: 0.0012079974751742848",
            "extra": "mean: 41.87252633333571 msec\nrounds: 3"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_sequential",
            "value": 1908.1697141374252,
            "unit": "iter/sec",
            "range": "stddev: 0.0000851939779580382",
            "extra": "mean: 524.0624000009575 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_shuffle",
            "value": 1670.886769687473,
            "unit": "iter/sec",
            "range": "stddev: 0.000007869785059314481",
            "extra": "mean: 598.484599998983 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[0]",
            "value": 7.577097619913149,
            "unit": "iter/sec",
            "range": "stddev: 0.0014410669483457359",
            "extra": "mean: 131.9766551999976 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[1]",
            "value": 7.6221002455148215,
            "unit": "iter/sec",
            "range": "stddev: 0.0005309685319970983",
            "extra": "mean: 131.19743480000068 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[2]",
            "value": 15.2039969069841,
            "unit": "iter/sec",
            "range": "stddev: 0.0003365825513795801",
            "extra": "mean: 65.77217859999962 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[4]",
            "value": 22.884800459278196,
            "unit": "iter/sec",
            "range": "stddev: 0.0006112755315219828",
            "extra": "mean: 43.697125599999254 msec\nrounds: 5"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "committer": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "distinct": false,
          "id": "6f113a472656eb928f05fa26e7df646f51f63b33",
          "message": "fix(python): keep thread pools alive while the interpreter shuts down\n\nA loader freed during shutdown (module teardown, or a reference cycle\nthe last collection frees) drops its pool, which wakes the pool's\nthreads. Each then re-attaches to a finalizing interpreter, which CPython\n3.13 answers with `pthread_exit`: that unwinds through Rust frames, and\nRust aborts the process (exit code 134). 3.14+ parks such threads\ninstead. The race was not reproduced locally, but the sdist makes 3.13\ninstallable, and loaders in cycles are now collected, possibly last.\n\nThe package registers `_keep_pools_alive` with `atexit`, which runs\nbefore shutdown starts: it leaks one reference to every live pool (the\nbinding tracks them as loaders are built or rebuilt after a fork), so\ntheir threads stay parked until the process exits.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-10-25T15:38:10+01:00",
          "tree_id": "d408318fad649da97679705bbdd72a6751993502",
          "url": "https://github.com/AzHicham/dataloader-rs/commit/6f113a472656eb928f05fa26e7df646f51f63b33"
        },
        "date": 1792939793347,
        "tool": "pytest",
        "benches": [
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[1]",
            "value": 1130.5638438458022,
            "unit": "iter/sec",
            "range": "stddev: 0.000021890346301681",
            "extra": "mean: 884.5143999991478 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[64]",
            "value": 4422.649627115148,
            "unit": "iter/sec",
            "range": "stddev: 0.0000060708888758847794",
            "extra": "mean: 226.10879999831468 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[4096]",
            "value": 4202.969818513664,
            "unit": "iter/sec",
            "range": "stddev: 0.000023678637430864852",
            "extra": "mean: 237.92699999773959 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[1]",
            "value": 570.4592470768589,
            "unit": "iter/sec",
            "range": "stddev: 0.00021775107247987534",
            "extra": "mean: 1.7529735999971763 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[64]",
            "value": 3358.4884115568925,
            "unit": "iter/sec",
            "range": "stddev: 0.000008469541303747683",
            "extra": "mean: 297.7529999981243 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[4096]",
            "value": 2530.8497935771643,
            "unit": "iter/sec",
            "range": "stddev: 0.00012226921351378675",
            "extra": "mean: 395.1241999970989 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[64]",
            "value": 6648.007924393036,
            "unit": "iter/sec",
            "range": "stddev: 0.000036825775788264054",
            "extra": "mean: 150.42100000073333 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[4096]",
            "value": 7428.460213645095,
            "unit": "iter/sec",
            "range": "stddev: 0.000017035684937494616",
            "extra": "mean: 134.6174000047995 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[64]",
            "value": 7191.037091541502,
            "unit": "iter/sec",
            "range": "stddev: 0.0000123485602025628",
            "extra": "mean: 139.06199999667024 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[4096]",
            "value": 4182.266520752302,
            "unit": "iter/sec",
            "range": "stddev: 0.0000927295922107619",
            "extra": "mean: 239.1048000021101 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[0-1]",
            "value": 46.934172331102275,
            "unit": "iter/sec",
            "range": "stddev: 0.00008448821500592318",
            "extra": "mean: 21.30643729999946 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[1-1]",
            "value": 46.88192819669975,
            "unit": "iter/sec",
            "range": "stddev: 0.000020970694686719723",
            "extra": "mean: 21.330180699999346 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[0-4]",
            "value": 178.7541312537006,
            "unit": "iter/sec",
            "range": "stddev: 0.000024674262823399086",
            "extra": "mean: 5.594276300001866 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[1-4]",
            "value": 176.63810558034146,
            "unit": "iter/sec",
            "range": "stddev: 0.00019872697635565944",
            "extra": "mean: 5.6612925999999675 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_sequential",
            "value": 6.55806336233717,
            "unit": "iter/sec",
            "range": "stddev: 0.0003006606112926386",
            "extra": "mean: 152.48404060000098 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[1]",
            "value": 14.109951497916407,
            "unit": "iter/sec",
            "range": "stddev: 0.00008483407353949595",
            "extra": "mean: 70.87196580000068 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[2]",
            "value": 14.128029691332324,
            "unit": "iter/sec",
            "range": "stddev: 0.00011787961539602236",
            "extra": "mean: 70.78127819999622 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[4]",
            "value": 14.1252469202626,
            "unit": "iter/sec",
            "range": "stddev: 0.00005927248998266287",
            "extra": "mean: 70.79522260000317 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_local_files[0]",
            "value": 32.15220411011424,
            "unit": "iter/sec",
            "range": "stddev: 0.0002372677259113072",
            "extra": "mean: 31.10206679999976 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_local_files[4]",
            "value": 69.3273889996538,
            "unit": "iter/sec",
            "range": "stddev: 0.0006911874054003912",
            "extra": "mean: 14.424313599997163 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_image_augment[0]",
            "value": 24.163748716808772,
            "unit": "iter/sec",
            "range": "stddev: 0.00026163549031838455",
            "extra": "mean: 41.38430719999917 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_image_augment[4]",
            "value": 50.07755811890612,
            "unit": "iter/sec",
            "range": "stddev: 0.0004918829041853851",
            "extra": "mean: 19.969024800002444 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_remote_threads",
            "value": 3.0839527336750905,
            "unit": "iter/sec",
            "range": "stddev: 0.0002987837270472947",
            "extra": "mean: 324.2591849999978 msec\nrounds: 3"
          },
          {
            "name": "bench/test_bench_real_world.py::test_remote_items_in_parallel",
            "value": 24.51746883547581,
            "unit": "iter/sec",
            "range": "stddev: 0.00007148948188071425",
            "extra": "mean: 40.78724466666964 msec\nrounds: 3"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_sequential",
            "value": 1738.185466474526,
            "unit": "iter/sec",
            "range": "stddev: 0.00002283243990838515",
            "extra": "mean: 575.3126000001885 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_shuffle",
            "value": 1678.9154743382958,
            "unit": "iter/sec",
            "range": "stddev: 0.000011890101153551665",
            "extra": "mean: 595.6225999966591 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[0]",
            "value": 5.879336675457056,
            "unit": "iter/sec",
            "range": "stddev: 0.0000800816276868923",
            "extra": "mean: 170.08721480000304 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[1]",
            "value": 5.873346903051443,
            "unit": "iter/sec",
            "range": "stddev: 0.00012421451799279364",
            "extra": "mean: 170.26067359999786 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[2]",
            "value": 11.723040156448528,
            "unit": "iter/sec",
            "range": "stddev: 0.00013116373223952894",
            "extra": "mean: 85.30210480000164 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[4]",
            "value": 22.43897061114513,
            "unit": "iter/sec",
            "range": "stddev: 0.0003632359382522012",
            "extra": "mean: 44.56532420000201 msec\nrounds: 5"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "committer": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "distinct": true,
          "id": "d8decabc6b91ff94c2023936bee7e85bba122cc6",
          "message": "fix(python): dropping an iterator waits for its batches in flight\n\nThe batch tasks of a parallel or async epoch hold the dataset, transform\nand collator until they exit, which can be after the consumer has taken\ntheir batch or dropped the iterator. The last references to these Python\nobjects then went away later, on a pool thread, so a reference cycle\nthrough a loader (a collate_fn or transform bound to the object that keeps\nit) survived the gc.collect() that freed the iterator.\n\nDropping a PyDataloaderIter now ends its epoch and waits, with the\ninterpreter released and for at most 5 s, for its tasks to exit: the batch\ntasks of a parallel epoch; the driver, batch tasks and pool jobs of an\nasync one. Each holds a sender of a channel nothing is sent on; the\nreceiver disconnects when the last one is gone. A forked child, where\nthose tasks do not exist, does not wait, nor does anything once atexit\nhas run: pool threads can no longer attach then.\n\nInterpreter shutdown with an epoch left unfinished\n(test_par_interpreter_exits_cleanly_with_live_loaders, debug builds, about\n1 run in 200): a pool thread that started too late to attach for its\nwhole life ran a task whose Python::attach panicked (\"cannot attach while\nit is finalizing\"); the tasks' attaches now fail the batch with a\nRuntimeError instead. A pool thread could also be the process's first\nattach from a detached thread and trip PyO3's \"is initialized\" assertion\nwhile the interpreter finished shutting down: the module makes that first\nattach at import.\n\nThe cycle tests take every batch before the collect: a batch still being\ncollated is not garbage, the pool thread's frame refers to the object\nuntil collate_fn returns. An async variant is added.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-11-09T15:22:35Z",
          "tree_id": "9191cdf49bdab8fc6164ae8ded3d3ac01cecb7a8",
          "url": "https://github.com/AzHicham/dataloader-rs/commit/d8decabc6b91ff94c2023936bee7e85bba122cc6"
        },
        "date": 1794237988662,
        "tool": "pytest",
        "benches": [
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[1]",
            "value": 972.9920751775086,
            "unit": "iter/sec",
            "range": "stddev: 0.000010194639291982586",
            "extra": "mean: 1.0277575999964483 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[64]",
            "value": 4197.088563722327,
            "unit": "iter/sec",
            "range": "stddev: 0.000012638432718699843",
            "extra": "mean: 238.2603999933508 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[4096]",
            "value": 4457.269494365571,
            "unit": "iter/sec",
            "range": "stddev: 0.000023719263815679996",
            "extra": "mean: 224.3526000086149 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[1]",
            "value": 541.196997873444,
            "unit": "iter/sec",
            "range": "stddev: 0.00004441188452174486",
            "extra": "mean: 1.8477559999951154 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[64]",
            "value": 2324.0561659610644,
            "unit": "iter/sec",
            "range": "stddev: 0.000016758298970079736",
            "extra": "mean: 430.28219999428075 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[4096]",
            "value": 3127.6095992812125,
            "unit": "iter/sec",
            "range": "stddev: 0.000028200395923596453",
            "extra": "mean: 319.7329999977683 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[64]",
            "value": 7101.88938655985,
            "unit": "iter/sec",
            "range": "stddev: 0.000004808164547598898",
            "extra": "mean: 140.80760000183545 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[4096]",
            "value": 8308.642816325964,
            "unit": "iter/sec",
            "range": "stddev: 0.000025208938641115774",
            "extra": "mean: 120.35660000151438 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[64]",
            "value": 5621.502020445951,
            "unit": "iter/sec",
            "range": "stddev: 0.000015336249996685093",
            "extra": "mean: 177.8883999975278 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[4096]",
            "value": 4110.888757700939,
            "unit": "iter/sec",
            "range": "stddev: 0.0000203623385086789",
            "extra": "mean: 243.25640000029125 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[0-1]",
            "value": 37.08368501646362,
            "unit": "iter/sec",
            "range": "stddev: 0.0005402554757116409",
            "extra": "mean: 26.966036399997506 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[1-1]",
            "value": 33.88846065924161,
            "unit": "iter/sec",
            "range": "stddev: 0.0019334140438690495",
            "extra": "mean: 29.50856959999726 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[0-4]",
            "value": 94.72901070841124,
            "unit": "iter/sec",
            "range": "stddev: 0.00028080012655494523",
            "extra": "mean: 10.556428199996049 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[1-4]",
            "value": 90.0798007045679,
            "unit": "iter/sec",
            "range": "stddev: 0.0007864616394270386",
            "extra": "mean: 11.101267899999812 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_sequential",
            "value": 5.6277269833460855,
            "unit": "iter/sec",
            "range": "stddev: 0.005436378256177129",
            "extra": "mean: 177.69163339999636 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[1]",
            "value": 13.825899702863305,
            "unit": "iter/sec",
            "range": "stddev: 0.0002591758012885831",
            "extra": "mean: 72.32802360000505 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[2]",
            "value": 13.70948098460567,
            "unit": "iter/sec",
            "range": "stddev: 0.0011786679611002556",
            "extra": "mean: 72.94222159999322 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[4]",
            "value": 13.777745158198652,
            "unit": "iter/sec",
            "range": "stddev: 0.0011552919034180306",
            "extra": "mean: 72.58081700001071 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_local_files[0]",
            "value": 33.7272748741647,
            "unit": "iter/sec",
            "range": "stddev: 0.0008793212579117813",
            "extra": "mean: 29.649593800002094 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_local_files[4]",
            "value": 62.49176827179403,
            "unit": "iter/sec",
            "range": "stddev: 0.0006364764220079517",
            "extra": "mean: 16.002107600007776 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_image_augment[0]",
            "value": 19.932253777482725,
            "unit": "iter/sec",
            "range": "stddev: 0.0018818768228465394",
            "extra": "mean: 50.169941200010726 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_image_augment[4]",
            "value": 39.66531140082738,
            "unit": "iter/sec",
            "range": "stddev: 0.0012603403147631784",
            "extra": "mean: 25.210945399993534 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_remote_threads",
            "value": 3.0908803386035784,
            "unit": "iter/sec",
            "range": "stddev: 0.000009018853428038997",
            "extra": "mean: 323.53242133333043 msec\nrounds: 3"
          },
          {
            "name": "bench/test_bench_real_world.py::test_remote_item_concurrency",
            "value": 24.561643839425958,
            "unit": "iter/sec",
            "range": "stddev: 0.00007221866126765412",
            "extra": "mean: 40.71388733333947 msec\nrounds: 3"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_sequential",
            "value": 1484.5980376653126,
            "unit": "iter/sec",
            "range": "stddev: 0.00011170937813935068",
            "extra": "mean: 673.5829999968246 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_shuffle",
            "value": 1684.4454266580506,
            "unit": "iter/sec",
            "range": "stddev: 0.00001061260452602363",
            "extra": "mean: 593.6672000018461 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[0]",
            "value": 4.651871766246168,
            "unit": "iter/sec",
            "range": "stddev: 0.0017318662079332627",
            "extra": "mean: 214.96723259999726 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[1]",
            "value": 4.528387961023762,
            "unit": "iter/sec",
            "range": "stddev: 0.008027228706422872",
            "extra": "mean: 220.82913579999968 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[2]",
            "value": 8.706996769857183,
            "unit": "iter/sec",
            "range": "stddev: 0.0013730219237166514",
            "extra": "mean: 114.85016320000341 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[4]",
            "value": 11.81679149101879,
            "unit": "iter/sec",
            "range": "stddev: 0.0016648360746489188",
            "extra": "mean: 84.6253402000059 msec\nrounds: 5"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "committer": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "distinct": true,
          "id": "acb2322cb75c7ad04b4c55cc47a3dcd528692b2c",
          "message": "docs(examples): python examples\n\nexamples/python: three small offline examples that write their own PNG\ntiles and read them with FileDataset: all in Rust (transforms.Compose +\nImageCollator + torch.from_dlpack), Rust and torch mixed (Rust decode,\na torch op, Image.from_array, Rust Normalize, (batch, coords) batches),\nand torchvision transforms on Rust-fetched bytes with torch.stack.\ntests/test_examples.py runs them, skipped without torch or torchvision.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-11-09T15:41:31Z",
          "tree_id": "ab36322fb25627c6ff9d06509c4036581d611ed1",
          "url": "https://github.com/AzHicham/dataloader-rs/commit/acb2322cb75c7ad04b4c55cc47a3dcd528692b2c"
        },
        "date": 1794239195498,
        "tool": "pytest",
        "benches": [
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[1]",
            "value": 1040.9221904464819,
            "unit": "iter/sec",
            "range": "stddev: 0.000003725070783567719",
            "extra": "mean: 960.6865999955971 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[64]",
            "value": 3258.405219165526,
            "unit": "iter/sec",
            "range": "stddev: 0.00002826924233873853",
            "extra": "mean: 306.89860000165936 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[4096]",
            "value": 3421.978547064705,
            "unit": "iter/sec",
            "range": "stddev: 0.0000149535186758633",
            "extra": "mean: 292.22859998867534 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[1]",
            "value": 739.0931652077469,
            "unit": "iter/sec",
            "range": "stddev: 0.000032382210622842466",
            "extra": "mean: 1.353009399997518 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[64]",
            "value": 4294.149221783328,
            "unit": "iter/sec",
            "range": "stddev: 0.000007308468482025731",
            "extra": "mean: 232.8749999946922 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[4096]",
            "value": 2857.2244921678634,
            "unit": "iter/sec",
            "range": "stddev: 0.00007150462202316807",
            "extra": "mean: 349.98999999515945 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[64]",
            "value": 4650.163546306856,
            "unit": "iter/sec",
            "range": "stddev: 0.000008448932051025623",
            "extra": "mean: 215.04619999745955 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[4096]",
            "value": 5174.114114001853,
            "unit": "iter/sec",
            "range": "stddev: 0.000011286323759743158",
            "extra": "mean: 193.26980000187177 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[64]",
            "value": 8191.7391226878835,
            "unit": "iter/sec",
            "range": "stddev: 0.000004787035164304424",
            "extra": "mean: 122.07419999867852 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[4096]",
            "value": 4378.233872916347,
            "unit": "iter/sec",
            "range": "stddev: 0.000056402188151876464",
            "extra": "mean: 228.40260000407397 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[0-1]",
            "value": 53.93376281327465,
            "unit": "iter/sec",
            "range": "stddev: 0.00001766013230713362",
            "extra": "mean: 18.541261500001838 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[1-1]",
            "value": 53.72003853486954,
            "unit": "iter/sec",
            "range": "stddev: 0.000035503822093448345",
            "extra": "mean: 18.61502760000633 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[0-4]",
            "value": 191.56677832051892,
            "unit": "iter/sec",
            "range": "stddev: 0.00021793919012742192",
            "extra": "mean: 5.220111800005611 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[1-4]",
            "value": 180.61237746361275,
            "unit": "iter/sec",
            "range": "stddev: 0.0004779314199782487",
            "extra": "mean: 5.536719100004461 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_sequential",
            "value": 7.167863134504461,
            "unit": "iter/sec",
            "range": "stddev: 0.00003455803470219616",
            "extra": "mean: 139.5115924000038 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[1]",
            "value": 14.32304907281246,
            "unit": "iter/sec",
            "range": "stddev: 0.00003745956179616607",
            "extra": "mean: 69.8175363999951 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[2]",
            "value": 14.334335409453583,
            "unit": "iter/sec",
            "range": "stddev: 0.000009948364416753437",
            "extra": "mean: 69.7625645999949 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[4]",
            "value": 14.33137268785317,
            "unit": "iter/sec",
            "range": "stddev: 0.000017347817787512914",
            "extra": "mean: 69.77698660000442 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_local_files[0]",
            "value": 45.021921218469046,
            "unit": "iter/sec",
            "range": "stddev: 0.00041600527121745783",
            "extra": "mean: 22.21140219999711 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_local_files[4]",
            "value": 101.54944137652475,
            "unit": "iter/sec",
            "range": "stddev: 0.00017818065551047612",
            "extra": "mean: 9.847419999999829 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_image_augment[0]",
            "value": 39.6947139883109,
            "unit": "iter/sec",
            "range": "stddev: 0.0010055285897667314",
            "extra": "mean: 25.19227120000096 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_image_augment[4]",
            "value": 76.67455581395136,
            "unit": "iter/sec",
            "range": "stddev: 0.0005913235059059093",
            "extra": "mean: 13.042136199999277 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_remote_threads",
            "value": 3.094842357009035,
            "unit": "iter/sec",
            "range": "stddev: 0.00021918939985033544",
            "extra": "mean: 323.1182350000002 msec\nrounds: 3"
          },
          {
            "name": "bench/test_bench_real_world.py::test_remote_item_concurrency",
            "value": 24.63489140672971,
            "unit": "iter/sec",
            "range": "stddev: 0.000015463491401612233",
            "extra": "mean: 40.592831666666974 msec\nrounds: 3"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_sequential",
            "value": 1366.0347481132387,
            "unit": "iter/sec",
            "range": "stddev: 0.000013364145359442805",
            "extra": "mean: 732.0457999924201 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_shuffle",
            "value": 1321.6873294863226,
            "unit": "iter/sec",
            "range": "stddev: 0.000011130122900932895",
            "extra": "mean: 756.6085999997085 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[0]",
            "value": 6.737482549078305,
            "unit": "iter/sec",
            "range": "stddev: 0.00012418667591385877",
            "extra": "mean: 148.42338999999356 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[1]",
            "value": 6.720091628073194,
            "unit": "iter/sec",
            "range": "stddev: 0.00007806118484889685",
            "extra": "mean: 148.80749479999622 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[2]",
            "value": 13.329457198272072,
            "unit": "iter/sec",
            "range": "stddev: 0.0009233459280171679",
            "extra": "mean: 75.02180959999123 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[4]",
            "value": 24.316840967662955,
            "unit": "iter/sec",
            "range": "stddev: 0.00038658827126275953",
            "extra": "mean: 41.12376280002081 msec\nrounds: 5"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "committer": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "distinct": true,
          "id": "e2dfd310d1cafbb52f5c44221cc4a10ee2f1c30b",
          "message": "docs: shorter BENCH with charts\n\nBENCH.md is cut to the comparison with PyTorch: three bar charts (speed-up\nper workload on 3.13 and 3.14t, HTTP tiles, PNG tiles), each with its\nnumbers in a collapsed table, the cases where PyTorch is faster, the first\nbatch, and the commands to reproduce. The charts are SVG in light and dark,\ndrawn by bench/charts.py (standard library) from bench/results/summary.json.\n\nThe allocator settings move to bench/README.md, a short list of Rust\nreference results to benches/README.md, and the links that pointed at the\nremoved sections follow. compare_async.py gains the torch 32 and 64 worker\nloaders shown in the HTTP chart. The README's performance table becomes the\nspeed-up chart.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-11-09T16:20:03Z",
          "tree_id": "68341dfdfeba848652b58672f98388568c081393",
          "url": "https://github.com/AzHicham/dataloader-rs/commit/e2dfd310d1cafbb52f5c44221cc4a10ee2f1c30b"
        },
        "date": 1794241493398,
        "tool": "pytest",
        "benches": [
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[1]",
            "value": 1418.71420226378,
            "unit": "iter/sec",
            "range": "stddev: 0.000008005525275809008",
            "extra": "mean: 704.86360001496 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[64]",
            "value": 4717.341608182368,
            "unit": "iter/sec",
            "range": "stddev: 0.000006815490980638132",
            "extra": "mean: 211.98379999987083 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[4096]",
            "value": 5152.811786662416,
            "unit": "iter/sec",
            "range": "stddev: 0.000010409825834135163",
            "extra": "mean: 194.06879998769 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[1]",
            "value": 863.7462714249328,
            "unit": "iter/sec",
            "range": "stddev: 0.000025831090964030762",
            "extra": "mean: 1.1577473999977883 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[64]",
            "value": 4587.522123379889,
            "unit": "iter/sec",
            "range": "stddev: 0.000007948011976430622",
            "extra": "mean: 217.98259999741276 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[4096]",
            "value": 3524.2290748214136,
            "unit": "iter/sec",
            "range": "stddev: 0.00007871465474003554",
            "extra": "mean: 283.75000000551154 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[64]",
            "value": 6600.1895572913145,
            "unit": "iter/sec",
            "range": "stddev: 0.000008848443623523156",
            "extra": "mean: 151.51080000350703 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[4096]",
            "value": 7541.819388422941,
            "unit": "iter/sec",
            "range": "stddev: 0.000008601343701744562",
            "extra": "mean: 132.594000001518 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[64]",
            "value": 10482.180292484782,
            "unit": "iter/sec",
            "range": "stddev: 0.000002835755650989704",
            "extra": "mean: 95.4000000092492 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[4096]",
            "value": 5856.673152011108,
            "unit": "iter/sec",
            "range": "stddev: 0.0000385205462084035",
            "extra": "mean: 170.74539999839544 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[0-1]",
            "value": 53.942290584827106,
            "unit": "iter/sec",
            "range": "stddev: 0.0034744538106357254",
            "extra": "mean: 18.53833029999805 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[1-1]",
            "value": 60.51740517488289,
            "unit": "iter/sec",
            "range": "stddev: 0.00012242370655751402",
            "extra": "mean: 16.52417180000043 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[0-4]",
            "value": 186.89220319381522,
            "unit": "iter/sec",
            "range": "stddev: 0.00002821685826457711",
            "extra": "mean: 5.350677999996378 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[1-4]",
            "value": 179.86457456587644,
            "unit": "iter/sec",
            "range": "stddev: 0.00017481849668840265",
            "extra": "mean: 5.559738499999867 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_sequential",
            "value": 7.651004802252736,
            "unit": "iter/sec",
            "range": "stddev: 0.000704350906954395",
            "extra": "mean: 130.70178699999815 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[1]",
            "value": 14.45384487826561,
            "unit": "iter/sec",
            "range": "stddev: 0.00004561602127451925",
            "extra": "mean: 69.18574319997788 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[2]",
            "value": 14.458337165030137,
            "unit": "iter/sec",
            "range": "stddev: 0.00005972853390774897",
            "extra": "mean: 69.16424680001683 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[4]",
            "value": 14.471487834733761,
            "unit": "iter/sec",
            "range": "stddev: 0.00005016865224654218",
            "extra": "mean: 69.10139520000484 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_local_files[0]",
            "value": 58.36572173691885,
            "unit": "iter/sec",
            "range": "stddev: 0.00008367168560172213",
            "extra": "mean: 17.1333441999991 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_local_files[4]",
            "value": 100.36793681219822,
            "unit": "iter/sec",
            "range": "stddev: 0.0007458760736418239",
            "extra": "mean: 9.963341200000286 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_image_augment[0]",
            "value": 56.114015329465104,
            "unit": "iter/sec",
            "range": "stddev: 0.0002579426820140273",
            "extra": "mean: 17.820859799974187 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_image_augment[4]",
            "value": 86.34761487760439,
            "unit": "iter/sec",
            "range": "stddev: 0.000698669960463192",
            "extra": "mean: 11.581095800011099 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_remote_threads",
            "value": 3.098368234041732,
            "unit": "iter/sec",
            "range": "stddev: 0.00003562644705659082",
            "extra": "mean: 322.75053333332454 msec\nrounds: 3"
          },
          {
            "name": "bench/test_bench_real_world.py::test_remote_item_concurrency",
            "value": 24.650280513205356,
            "unit": "iter/sec",
            "range": "stddev: 0.00003339616605028965",
            "extra": "mean: 40.56748966667101 msec\nrounds: 3"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_sequential",
            "value": 1791.8642196778326,
            "unit": "iter/sec",
            "range": "stddev: 0.000059799818527923996",
            "extra": "mean: 558.0780000059349 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_shuffle",
            "value": 1797.15316560171,
            "unit": "iter/sec",
            "range": "stddev: 0.00001324544748298769",
            "extra": "mean: 556.4356000036241 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[0]",
            "value": 7.644416773694486,
            "unit": "iter/sec",
            "range": "stddev: 0.000609155951835989",
            "extra": "mean: 130.8144269999957 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[1]",
            "value": 7.732705044657021,
            "unit": "iter/sec",
            "range": "stddev: 0.0003371270013548085",
            "extra": "mean: 129.32085139998435 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[2]",
            "value": 14.269673582555207,
            "unit": "iter/sec",
            "range": "stddev: 0.008580528909028511",
            "extra": "mean: 70.07868780001445 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[4]",
            "value": 22.8292698579946,
            "unit": "iter/sec",
            "range": "stddev: 0.0022001329505315975",
            "extra": "mean: 43.80341579999367 msec\nrounds: 5"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "committer": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "distinct": true,
          "id": "94fbd21185bf9ff62f5c2b1e451b9cc24aafd8ec",
          "message": "docs: return_indices in the tiles example\n\nThe tiles examples now batch the images alone and look the coordinates up\nwith each batch's indices: in Python, `transform=` a Rust `Compose`,\n`collate_fn=ImageCollator()` and `return_indices=True`, then\n`coords[indices]`, which keeps the whole loading path out of the\ninterpreter; in Rust, `iter_with_indices()` with the plain `ImageCollator`.\n\nThe Python README describes this form first under \"Per-item metadata\" and\nkeeps the Python transform returning `(image, metadata)` as the way to mix\nPython and Rust work on each item.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-11-09T21:37:30Z",
          "tree_id": "e800bfc1f5eb0b8dc7b240242fea999ed82c5bd5",
          "url": "https://github.com/AzHicham/dataloader-rs/commit/94fbd21185bf9ff62f5c2b1e451b9cc24aafd8ec"
        },
        "date": 1794260517524,
        "tool": "pytest",
        "benches": [
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[1]",
            "value": 830.0096978286035,
            "unit": "iter/sec",
            "range": "stddev: 0.000016770471630405415",
            "extra": "mean: 1.204805200006831 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[64]",
            "value": 2749.326827274609,
            "unit": "iter/sec",
            "range": "stddev: 0.000007713865522186691",
            "extra": "mean: 363.7254000068424 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[4096]",
            "value": 2849.394133428199,
            "unit": "iter/sec",
            "range": "stddev: 0.00003365085619306704",
            "extra": "mean: 350.9517999873424 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[1]",
            "value": 596.2003910545242,
            "unit": "iter/sec",
            "range": "stddev: 0.000021287748200315585",
            "extra": "mean: 1.6772884000147315 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[64]",
            "value": 2745.8617117601293,
            "unit": "iter/sec",
            "range": "stddev: 0.000022992257514405856",
            "extra": "mean: 364.18440000716146 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[4096]",
            "value": 2187.576838660543,
            "unit": "iter/sec",
            "range": "stddev: 0.00009381344865171218",
            "extra": "mean: 457.12679999496686 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[64]",
            "value": 3889.419146254486,
            "unit": "iter/sec",
            "range": "stddev: 0.000009787008989074694",
            "extra": "mean: 257.1078000073612 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[4096]",
            "value": 4254.261919491,
            "unit": "iter/sec",
            "range": "stddev: 0.000009982421961937581",
            "extra": "mean: 235.0584000055278 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[64]",
            "value": 6128.359720320079,
            "unit": "iter/sec",
            "range": "stddev: 0.000017194582085409145",
            "extra": "mean: 163.1757999916772 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[4096]",
            "value": 2775.7822987857144,
            "unit": "iter/sec",
            "range": "stddev: 0.00011795820782216595",
            "extra": "mean: 360.2587999921525 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[0-1]",
            "value": 47.25427678021616,
            "unit": "iter/sec",
            "range": "stddev: 0.000037297955825924396",
            "extra": "mean: 21.16210570000021 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[1-1]",
            "value": 47.11811674579802,
            "unit": "iter/sec",
            "range": "stddev: 0.00002500755753169954",
            "extra": "mean: 21.22325909999745 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[0-4]",
            "value": 180.72357853351994,
            "unit": "iter/sec",
            "range": "stddev: 0.00006551065614097234",
            "extra": "mean: 5.533312300002535 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[1-4]",
            "value": 181.50086550524574,
            "unit": "iter/sec",
            "range": "stddev: 0.00005112242231647402",
            "extra": "mean: 5.509615599993367 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_sequential",
            "value": 6.567570719966472,
            "unit": "iter/sec",
            "range": "stddev: 0.00018780779624575906",
            "extra": "mean: 152.26330139998936 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[1]",
            "value": 14.13326681275931,
            "unit": "iter/sec",
            "range": "stddev: 0.00005801580733015796",
            "extra": "mean: 70.75504999999112 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[2]",
            "value": 14.146021074667228,
            "unit": "iter/sec",
            "range": "stddev: 0.00006563811824560628",
            "extra": "mean: 70.69125620000705 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[4]",
            "value": 14.15322721971817,
            "unit": "iter/sec",
            "range": "stddev: 0.00007958239544620501",
            "extra": "mean: 70.65526360000831 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_local_files[0]",
            "value": 33.382085643951285,
            "unit": "iter/sec",
            "range": "stddev: 0.00019403920558384846",
            "extra": "mean: 29.956186999993406 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_local_files[4]",
            "value": 65.54693793929675,
            "unit": "iter/sec",
            "range": "stddev: 0.0006832806676380296",
            "extra": "mean: 15.256242800023756 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_image_augment[0]",
            "value": 24.66751933400274,
            "unit": "iter/sec",
            "range": "stddev: 0.001351046209844384",
            "extra": "mean: 40.53913920000696 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_image_augment[4]",
            "value": 50.229591425662775,
            "unit": "iter/sec",
            "range": "stddev: 0.0009488770546429916",
            "extra": "mean: 19.908583200003704 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_remote_threads",
            "value": 3.0936703647675707,
            "unit": "iter/sec",
            "range": "stddev: 0.00020221554988839727",
            "extra": "mean: 323.24064366667926 msec\nrounds: 3"
          },
          {
            "name": "bench/test_bench_real_world.py::test_remote_item_concurrency",
            "value": 24.622917258229037,
            "unit": "iter/sec",
            "range": "stddev: 0.00005783690580822699",
            "extra": "mean: 40.61257200000531 msec\nrounds: 3"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_sequential",
            "value": 1121.4073752139427,
            "unit": "iter/sec",
            "range": "stddev: 0.000015736109550500226",
            "extra": "mean: 891.7366000105176 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_shuffle",
            "value": 1082.8065479514444,
            "unit": "iter/sec",
            "range": "stddev: 0.0000017061626708291393",
            "extra": "mean: 923.5259999968548 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[0]",
            "value": 5.897701849008118,
            "unit": "iter/sec",
            "range": "stddev: 0.00010299571374672058",
            "extra": "mean: 169.55757099999573 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[1]",
            "value": 5.897684269788242,
            "unit": "iter/sec",
            "range": "stddev: 0.00014657527276708564",
            "extra": "mean: 169.5580764000283 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[2]",
            "value": 11.774132807154457,
            "unit": "iter/sec",
            "range": "stddev: 0.00004712010709875354",
            "extra": "mean: 84.93194500000527 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[4]",
            "value": 21.271342899688413,
            "unit": "iter/sec",
            "range": "stddev: 0.0027087205140145856",
            "extra": "mean: 47.011606400019446 msec\nrounds: 5"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "committer": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "distinct": true,
          "id": "716c21c09759d766595a34566a9358068ad4c5bd",
          "message": "test: property tests of the location templates\n\nproptest (dev-dependency) checks the URL, path and object key templates\nwith hostile values: any Unicode, `/`, `\\`, `?`, `#`, `&`, `%`, `%2e`,\nbraces, spaces, control characters, empty and very long strings.\n\n- URL values cannot add a path segment, a query parameter or a\n  fragment: the parsed URL has the template's shape, the parser keeps\n  the text as it is, and each component decodes back to its value.\n- A value in the host cannot move it out of the template's domain.\n- Values next to the template's `.`, `%` or `%2e` cannot make a dot\n  segment.\n- Path values stay in their own component and key values are one valid\n  object_store key part, unless refused, and they are refused exactly\n  when they hold a separator, NUL or a control character (keys) or are\n  `.`, `..` or an empty key part.\n- Any template text is parsed or refused, never a panic; parsing the\n  text of any pieces gives the pieces back; unknown, unused, reserved\n  and duplicate names are errors, and only they are.\n- Locations never exceed the capacity computed at parse time, itself\n  at most 64 KiB.\n\nproptest-regressions keeps the seed of the %2e case fixed in the\nprevious commit.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>",
          "timestamp": "2026-11-10T09:22:41Z",
          "tree_id": "f3ebc96eb804bd9be83c21e865da360b2a2f6eae",
          "url": "https://github.com/AzHicham/dataloader-rs/commit/716c21c09759d766595a34566a9358068ad4c5bd"
        },
        "date": 1794302869880,
        "tool": "pytest",
        "benches": [
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[1]",
            "value": 1097.3883912379406,
            "unit": "iter/sec",
            "range": "stddev: 0.000022364081527237203",
            "extra": "mean: 911.254399977679 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[64]",
            "value": 3791.029362963407,
            "unit": "iter/sec",
            "range": "stddev: 0.000004371078047931343",
            "extra": "mean: 263.78060000524783 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[4096]",
            "value": 4095.81587818051,
            "unit": "iter/sec",
            "range": "stddev: 0.00001624347186647196",
            "extra": "mean: 244.15160000899047 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[1]",
            "value": 591.1682536966865,
            "unit": "iter/sec",
            "range": "stddev: 0.000007642364122569359",
            "extra": "mean: 1.6915658000016265 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[64]",
            "value": 2323.3941629547107,
            "unit": "iter/sec",
            "range": "stddev: 0.00002002710713205419",
            "extra": "mean: 430.40479998808223 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[4096]",
            "value": 2794.21552686713,
            "unit": "iter/sec",
            "range": "stddev: 0.00010555124550533006",
            "extra": "mean: 357.8821999894899 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[64]",
            "value": 4844.886125480014,
            "unit": "iter/sec",
            "range": "stddev: 0.000011876344235871319",
            "extra": "mean: 206.403200013483 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[4096]",
            "value": 5588.315503024792,
            "unit": "iter/sec",
            "range": "stddev: 0.000011358418001812004",
            "extra": "mean: 178.94479999540636 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[64]",
            "value": 7121.786828052366,
            "unit": "iter/sec",
            "range": "stddev: 0.000012249774117789804",
            "extra": "mean: 140.41419999557547 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[4096]",
            "value": 4478.095842032306,
            "unit": "iter/sec",
            "range": "stddev: 0.00007300307449220013",
            "extra": "mean: 223.30919999831167 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[0-1]",
            "value": 51.8564333485555,
            "unit": "iter/sec",
            "range": "stddev: 0.00003203874439797869",
            "extra": "mean: 19.284010399991303 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[1-1]",
            "value": 51.68522866711697,
            "unit": "iter/sec",
            "range": "stddev: 0.000015802988431043993",
            "extra": "mean: 19.347887699996136 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[0-4]",
            "value": 133.00087370944644,
            "unit": "iter/sec",
            "range": "stddev: 0.00014006919066319423",
            "extra": "mean: 7.518747599993958 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[1-4]",
            "value": 130.94236931690202,
            "unit": "iter/sec",
            "range": "stddev: 0.00035361798475348673",
            "extra": "mean: 7.636947500009228 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_sequential",
            "value": 7.012017386123778,
            "unit": "iter/sec",
            "range": "stddev: 0.00020529285892327272",
            "extra": "mean: 142.61231039998847 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[1]",
            "value": 14.291458757979152,
            "unit": "iter/sec",
            "range": "stddev: 0.00005444531529880648",
            "extra": "mean: 69.97186339999644 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[2]",
            "value": 14.295271328097282,
            "unit": "iter/sec",
            "range": "stddev: 0.00005144667992990127",
            "extra": "mean: 69.95320179998998 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[4]",
            "value": 14.287879552628151,
            "unit": "iter/sec",
            "range": "stddev: 0.00005056925065155658",
            "extra": "mean: 69.98939179999297 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_local_files[0]",
            "value": 43.83918391503279,
            "unit": "iter/sec",
            "range": "stddev: 0.0004183792026319406",
            "extra": "mean: 22.810643599984815 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_local_files[4]",
            "value": 99.5183372189594,
            "unit": "iter/sec",
            "range": "stddev: 0.0002925077293531203",
            "extra": "mean: 10.048399400000108 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_image_augment[0]",
            "value": 33.808668105696796,
            "unit": "iter/sec",
            "range": "stddev: 0.00017552193404125739",
            "extra": "mean: 29.57821339999782 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_image_augment[4]",
            "value": 68.50123758440758,
            "unit": "iter/sec",
            "range": "stddev: 0.0016490050317060395",
            "extra": "mean: 14.598276400010946 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_remote_threads",
            "value": 3.100779648665495,
            "unit": "iter/sec",
            "range": "stddev: 0.000017957278821209825",
            "extra": "mean: 322.49953666665004 msec\nrounds: 3"
          },
          {
            "name": "bench/test_bench_real_world.py::test_remote_item_concurrency",
            "value": 24.690802227624975,
            "unit": "iter/sec",
            "range": "stddev: 0.000036565269906805456",
            "extra": "mean: 40.500911666659555 msec\nrounds: 3"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_sequential",
            "value": 1512.5426083392595,
            "unit": "iter/sec",
            "range": "stddev: 0.000018887270068635035",
            "extra": "mean: 661.138399993888 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_shuffle",
            "value": 1489.9448094453512,
            "unit": "iter/sec",
            "range": "stddev: 0.000013847108492832556",
            "extra": "mean: 671.1658000085663 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[0]",
            "value": 6.482229501956332,
            "unit": "iter/sec",
            "range": "stddev: 0.00011658703229106521",
            "extra": "mean: 154.26791039999443 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[1]",
            "value": 6.466331374797138,
            "unit": "iter/sec",
            "range": "stddev: 0.00006012676158307252",
            "extra": "mean: 154.6471935999989 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[2]",
            "value": 12.842328017256685,
            "unit": "iter/sec",
            "range": "stddev: 0.00010045867939287733",
            "extra": "mean: 77.86750180000581 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[4]",
            "value": 16.81932400929773,
            "unit": "iter/sec",
            "range": "stddev: 0.00008267459150707664",
            "extra": "mean: 59.45542160001196 msec\nrounds: 5"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "committer": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "distinct": true,
          "id": "3b022a6a5460b489fc340a4ba378457edf4dc643",
          "message": "ci: update the actions and semantic-release to 26\n\nsemantic-release 26 and its plugins need Node.js 26. Its release notes\ngenerator loads conventional-changelog-writer 9, so the conventionalcommits\npreset can move to 10 and Renovate no longer holds it back.\n\nCo-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>",
          "timestamp": "2026-12-22T19:07:51Z",
          "tree_id": "015edef39d6d28a3faa49be77eb8a6581d169cad",
          "url": "https://github.com/AzHicham/dataloader-rs/commit/3b022a6a5460b489fc340a4ba378457edf4dc643"
        },
        "date": 1797966859914,
        "tool": "pytest",
        "benches": [
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[1]",
            "value": 833.8532408250682,
            "unit": "iter/sec",
            "range": "stddev: 0.000012528521375013459",
            "extra": "mean: 1.1992518000056407 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[64]",
            "value": 2602.1879195953784,
            "unit": "iter/sec",
            "range": "stddev: 0.000008345205367821707",
            "extra": "mean: 384.2920000010963 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[4096]",
            "value": 2840.263576422287,
            "unit": "iter/sec",
            "range": "stddev: 0.000003612344468193114",
            "extra": "mean: 352.080000004662 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[1]",
            "value": 624.9159488027183,
            "unit": "iter/sec",
            "range": "stddev: 0.000026032384039210556",
            "extra": "mean: 1.6002152000055503 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[64]",
            "value": 2206.0630554111885,
            "unit": "iter/sec",
            "range": "stddev: 0.000025292057102629257",
            "extra": "mean: 453.29620000984505 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[4096]",
            "value": 1742.7407875794281,
            "unit": "iter/sec",
            "range": "stddev: 0.00008627996561400674",
            "extra": "mean: 573.8087999816344 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[64]",
            "value": 3740.9720988989616,
            "unit": "iter/sec",
            "range": "stddev: 0.000010654477342561203",
            "extra": "mean: 267.31020001307115 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[4096]",
            "value": 4239.055605802117,
            "unit": "iter/sec",
            "range": "stddev: 0.000009510394461254094",
            "extra": "mean: 235.9016000241354 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[64]",
            "value": 5367.19676620701,
            "unit": "iter/sec",
            "range": "stddev: 0.000011605387449424821",
            "extra": "mean: 186.31700002060825 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[4096]",
            "value": 3175.583068868899,
            "unit": "iter/sec",
            "range": "stddev: 0.000051706062691528844",
            "extra": "mean: 314.90279999388804 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[0-1]",
            "value": 47.25514274056785,
            "unit": "iter/sec",
            "range": "stddev: 0.000038346449688214077",
            "extra": "mean: 21.161717899997257 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[1-1]",
            "value": 47.21951453718699,
            "unit": "iter/sec",
            "range": "stddev: 0.00002341450199059921",
            "extra": "mean: 21.177684900010263 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[0-4]",
            "value": 174.1346335848696,
            "unit": "iter/sec",
            "range": "stddev: 0.0003946676173810205",
            "extra": "mean: 5.7426830000054 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[1-4]",
            "value": 175.12494464293778,
            "unit": "iter/sec",
            "range": "stddev: 0.00042138425257210035",
            "extra": "mean: 5.710208800002192 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_sequential",
            "value": 6.565734027391664,
            "unit": "iter/sec",
            "range": "stddev: 0.000279380240476279",
            "extra": "mean: 152.30589539997936 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[1]",
            "value": 14.15188568485044,
            "unit": "iter/sec",
            "range": "stddev: 0.000058789027298725986",
            "extra": "mean: 70.66196139999192 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[2]",
            "value": 14.155997902117882,
            "unit": "iter/sec",
            "range": "stddev: 0.00006908416802693916",
            "extra": "mean: 70.64143459998604 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[4]",
            "value": 14.157517760147723,
            "unit": "iter/sec",
            "range": "stddev: 0.00008144327567168187",
            "extra": "mean: 70.63385099999095 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_local_files[0]",
            "value": 32.569501231165574,
            "unit": "iter/sec",
            "range": "stddev: 0.002498248025440555",
            "extra": "mean: 30.703571200012902 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_local_files[4]",
            "value": 69.85383545976342,
            "unit": "iter/sec",
            "range": "stddev: 0.0005028365522924195",
            "extra": "mean: 14.315606199977537 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_image_augment[0]",
            "value": 25.860506812556256,
            "unit": "iter/sec",
            "range": "stddev: 0.0021772290980613205",
            "extra": "mean: 38.66900240000177 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_image_augment[4]",
            "value": 55.31146911523633,
            "unit": "iter/sec",
            "range": "stddev: 0.00038026325539273597",
            "extra": "mean: 18.07943299999124 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_remote_threads",
            "value": 3.0954254284197793,
            "unit": "iter/sec",
            "range": "stddev: 0.0007463888680585927",
            "extra": "mean: 323.0573706666557 msec\nrounds: 3"
          },
          {
            "name": "bench/test_bench_real_world.py::test_remote_item_concurrency",
            "value": 24.641808114679314,
            "unit": "iter/sec",
            "range": "stddev: 0.00007092270687034306",
            "extra": "mean: 40.58143766667399 msec\nrounds: 3"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_sequential",
            "value": 1072.0023223805756,
            "unit": "iter/sec",
            "range": "stddev: 0.000015954295245313383",
            "extra": "mean: 932.8338000045733 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_shuffle",
            "value": 1040.443062278777,
            "unit": "iter/sec",
            "range": "stddev: 0.000008023023267521928",
            "extra": "mean: 961.1289999952533 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[0]",
            "value": 5.905699630872112,
            "unit": "iter/sec",
            "range": "stddev: 0.00014801452529480548",
            "extra": "mean: 169.32794800001147 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[1]",
            "value": 5.90491364327159,
            "unit": "iter/sec",
            "range": "stddev: 0.0001225790100658308",
            "extra": "mean: 169.3504867999991 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[2]",
            "value": 11.782243655005425,
            "unit": "iter/sec",
            "range": "stddev: 0.00009150174799242455",
            "extra": "mean: 84.87347819998377 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[4]",
            "value": 22.66351613574013,
            "unit": "iter/sec",
            "range": "stddev: 0.0003965557250461637",
            "extra": "mean: 44.12378000000672 msec\nrounds: 5"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "committer": {
            "email": "hicham.azimani-ext@wearewaiv.com",
            "name": "Hicham Azimani",
            "username": "AzHicham"
          },
          "distinct": false,
          "id": "aa46de57fc0ec89d34601bd3d91d12448e8c495b",
          "message": "fix: use aws-lc instead of ring for TLS\n\nrustls deprecates its ring provider, which has no post-quantum key exchange.\nreqwest now brings rustls with the aws-lc provider, so the crate no longer\ninstalls a provider for the whole process, nor depends on rustls directly.\nA provider installed by the application is still used.\n\nCo-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>",
          "timestamp": "2026-12-23T09:28:25+01:00",
          "tree_id": "ed298a66043628186bf9b362b03b94d56cac19df",
          "url": "https://github.com/AzHicham/dataloader-rs/commit/aa46de57fc0ec89d34601bd3d91d12448e8c495b"
        },
        "date": 1798016279928,
        "tool": "pytest",
        "benches": [
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[1]",
            "value": 786.2101259940864,
            "unit": "iter/sec",
            "range": "stddev: 0.000007119746925415583",
            "extra": "mean: 1.2719245999733175 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[64]",
            "value": 2661.7066649651224,
            "unit": "iter/sec",
            "range": "stddev: 0.000014210868113484956",
            "extra": "mean: 375.6988000077399 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential[4096]",
            "value": 2837.608758724777,
            "unit": "iter/sec",
            "range": "stddev: 0.000009811137258840576",
            "extra": "mean: 352.4093999658362 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[1]",
            "value": 599.5105356179628,
            "unit": "iter/sec",
            "range": "stddev: 0.000019232377158848428",
            "extra": "mean: 1.6680274000009376 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[64]",
            "value": 2650.538668962573,
            "unit": "iter/sec",
            "range": "stddev: 0.00001570228490641122",
            "extra": "mean: 377.2818000015832 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel[4096]",
            "value": 2096.837842768383,
            "unit": "iter/sec",
            "range": "stddev: 0.00006695767105664065",
            "extra": "mean: 476.90859998965607 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[64]",
            "value": 3612.226084962453,
            "unit": "iter/sec",
            "range": "stddev: 0.000026752619012242852",
            "extra": "mean: 276.83759999490576 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_sequential_getitems[4096]",
            "value": 4062.982733612171,
            "unit": "iter/sec",
            "range": "stddev: 0.000010655443632874926",
            "extra": "mean: 246.12459997115366 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[64]",
            "value": 6345.878288049777,
            "unit": "iter/sec",
            "range": "stddev: 0.000010165981961956033",
            "extra": "mean: 157.5826000134839 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_batch_size.py::test_batch_size_parallel_getitems[4096]",
            "value": 3344.3876490833095,
            "unit": "iter/sec",
            "range": "stddev: 0.0000482471014258702",
            "extra": "mean: 299.00840002028417 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[0-1]",
            "value": 47.22068559551712,
            "unit": "iter/sec",
            "range": "stddev: 0.00004181301479344667",
            "extra": "mean: 21.177159700005177 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[1-1]",
            "value": 47.146700541909674,
            "unit": "iter/sec",
            "range": "stddev: 0.0000498860910154137",
            "extra": "mean: 21.210391999989042 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[0-4]",
            "value": 179.4382337968183,
            "unit": "iter/sec",
            "range": "stddev: 0.00013966594325693908",
            "extra": "mean: 5.572948300039116 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_first_batch.py::test_first_batch[1-4]",
            "value": 180.7591893186344,
            "unit": "iter/sec",
            "range": "stddev: 0.00011524912410492459",
            "extra": "mean: 5.532222199985881 msec\nrounds: 10"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_sequential",
            "value": 6.57074628165379,
            "unit": "iter/sec",
            "range": "stddev: 0.00012613481964781408",
            "extra": "mean: 152.1897144000377 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[1]",
            "value": 14.15868643454988,
            "unit": "iter/sec",
            "range": "stddev: 0.0001022508878929768",
            "extra": "mean: 70.62802079999528 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[2]",
            "value": 14.138038794615369,
            "unit": "iter/sec",
            "range": "stddev: 0.00007278400952052625",
            "extra": "mean: 70.73116819999541 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_prefetch.py::test_overlap_prefetch_depth[4]",
            "value": 14.160949924217524,
            "unit": "iter/sec",
            "range": "stddev: 0.00019054236869554784",
            "extra": "mean: 70.61673160003465 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_local_files[0]",
            "value": 31.48005962047825,
            "unit": "iter/sec",
            "range": "stddev: 0.00022928107964148545",
            "extra": "mean: 31.766140599984283 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_local_files[4]",
            "value": 57.58667866238653,
            "unit": "iter/sec",
            "range": "stddev: 0.00012744459007062983",
            "extra": "mean: 17.365127200037023 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_image_augment[0]",
            "value": 23.349006789985097,
            "unit": "iter/sec",
            "range": "stddev: 0.006015846525152405",
            "extra": "mean: 42.8283742000076 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_image_augment[4]",
            "value": 47.51933892162178,
            "unit": "iter/sec",
            "range": "stddev: 0.0026711368747246596",
            "extra": "mean: 21.04406379999091 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_real_world.py::test_remote_threads",
            "value": 3.0930256284768176,
            "unit": "iter/sec",
            "range": "stddev: 0.0000835703258272499",
            "extra": "mean: 323.3080226666137 msec\nrounds: 3"
          },
          {
            "name": "bench/test_bench_real_world.py::test_remote_item_concurrency",
            "value": 24.646094204888733,
            "unit": "iter/sec",
            "range": "stddev: 0.00007196376171123697",
            "extra": "mean: 40.57438033332043 msec\nrounds: 3"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_sequential",
            "value": 1068.4041482154896,
            "unit": "iter/sec",
            "range": "stddev: 0.000007047593144421482",
            "extra": "mean: 935.9754000115572 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_sampler.py::test_sampler_shuffle",
            "value": 1054.800693295531,
            "unit": "iter/sec",
            "range": "stddev: 0.000013863693470182975",
            "extra": "mean: 948.0464000034772 usec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[0]",
            "value": 5.900804096084286,
            "unit": "iter/sec",
            "range": "stddev: 0.00007795664200673435",
            "extra": "mean: 169.46842899997137 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[1]",
            "value": 5.899985686987855,
            "unit": "iter/sec",
            "range": "stddev: 0.00009971983796588718",
            "extra": "mean: 169.49193660002493 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[2]",
            "value": 11.76672640924141,
            "unit": "iter/sec",
            "range": "stddev: 0.00013143237830050587",
            "extra": "mean: 84.98540419998335 msec\nrounds: 5"
          },
          {
            "name": "bench/test_bench_workers.py::test_num_workers[4]",
            "value": 21.658171530433727,
            "unit": "iter/sec",
            "range": "stddev: 0.0015168049065353807",
            "extra": "mean: 46.171949400013546 msec\nrounds: 5"
          }
        ]
      }
    ]
  }
}