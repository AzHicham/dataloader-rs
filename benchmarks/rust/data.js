window.BENCHMARK_DATA = {
  "lastUpdate": 1798016445551,
  "repoUrl": "https://github.com/AzHicham/dataloader-rs",
  "entries": {
    "Rust benchmarks": [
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
        "date": 1775377546019,
        "tool": "cargo",
        "benches": [
          {
            "name": "batch_size/sequential/bs/1",
            "value": 178239,
            "range": "± 13335",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/8",
            "value": 41699,
            "range": "± 873",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/32",
            "value": 22581,
            "range": "± 194",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/128",
            "value": 14112,
            "range": "± 179",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/512",
            "value": 9319,
            "range": "± 46",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1024",
            "value": 8640,
            "range": "± 72",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/4096",
            "value": 15655,
            "range": "± 1159",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1",
            "value": 866024,
            "range": "± 95232",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/8",
            "value": 337005,
            "range": "± 7143",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/32",
            "value": 287535,
            "range": "± 8182",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/128",
            "value": 192773,
            "range": "± 21159",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/512",
            "value": 179519,
            "range": "± 3077",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1024",
            "value": 195603,
            "range": "± 4026",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/4096",
            "value": 185064,
            "range": "± 9620",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/0",
            "value": 1988937,
            "range": "± 14937",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/1",
            "value": 2094890,
            "range": "± 8501",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/2",
            "value": 1829398,
            "range": "± 86961",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/4",
            "value": 1769057,
            "range": "± 81048",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/8",
            "value": 1258055,
            "range": "± 88446",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/0",
            "value": 757820,
            "range": "± 36695",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/1",
            "value": 1184704,
            "range": "± 24223",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/2",
            "value": 892646,
            "range": "± 56037",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/4",
            "value": 902214,
            "range": "± 42427",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/8",
            "value": 1186008,
            "range": "± 50366",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/inter4_intra4",
            "value": 979625,
            "range": "± 15549",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/1",
            "value": 354794,
            "range": "± 43378",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/2",
            "value": 322583,
            "range": "± 9329",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/4",
            "value": 364339,
            "range": "± 8429",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/8",
            "value": 286559,
            "range": "± 6538",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/16",
            "value": 361809,
            "range": "± 14084",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/1000",
            "value": 2667,
            "range": "± 107",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/1000",
            "value": 5169,
            "range": "± 71",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/10000",
            "value": 35894,
            "range": "± 1180",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/10000",
            "value": 57434,
            "range": "± 345",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/100000",
            "value": 364918,
            "range": "± 9325",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/100000",
            "value": 573778,
            "range": "± 4708",
            "unit": "ns/iter"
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
        "date": 1775506570417,
        "tool": "cargo",
        "benches": [
          {
            "name": "batch_size/sequential/bs/1",
            "value": 177799,
            "range": "± 4510",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/8",
            "value": 41299,
            "range": "± 136",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/32",
            "value": 22832,
            "range": "± 141",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/128",
            "value": 12779,
            "range": "± 80",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/512",
            "value": 9038,
            "range": "± 31",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1024",
            "value": 9646,
            "range": "± 32",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/4096",
            "value": 15072,
            "range": "± 89",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1",
            "value": 915912,
            "range": "± 18405",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/8",
            "value": 259357,
            "range": "± 5033",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/32",
            "value": 199748,
            "range": "± 6766",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/128",
            "value": 170626,
            "range": "± 3070",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/512",
            "value": 162965,
            "range": "± 35240",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1024",
            "value": 159134,
            "range": "± 7472",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/4096",
            "value": 161153,
            "range": "± 13636",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/0",
            "value": 2165540,
            "range": "± 15040",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/1",
            "value": 2289747,
            "range": "± 20817",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/2",
            "value": 1246583,
            "range": "± 7116",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/4",
            "value": 904920,
            "range": "± 16309",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/8",
            "value": 829984,
            "range": "± 35642",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/0",
            "value": 648042,
            "range": "± 9940",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/1",
            "value": 1160718,
            "range": "± 5341",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/2",
            "value": 692363,
            "range": "± 4370",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/4",
            "value": 506378,
            "range": "± 17847",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/8",
            "value": 716215,
            "range": "± 20506",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/inter4_intra4",
            "value": 620699,
            "range": "± 14506",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/1",
            "value": 216203,
            "range": "± 11782",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/2",
            "value": 221266,
            "range": "± 4827",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/4",
            "value": 196330,
            "range": "± 3447",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/8",
            "value": 187840,
            "range": "± 2418",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/16",
            "value": 178617,
            "range": "± 4986",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/1000",
            "value": 2789,
            "range": "± 41",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/1000",
            "value": 5511,
            "range": "± 29",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/10000",
            "value": 33774,
            "range": "± 156",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/10000",
            "value": 57866,
            "range": "± 880",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/100000",
            "value": 336438,
            "range": "± 862",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/100000",
            "value": 602811,
            "range": "± 3794",
            "unit": "ns/iter"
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
        "date": 1783344422412,
        "tool": "cargo",
        "benches": [
          {
            "name": "batch_size/sequential/bs/1",
            "value": 178170,
            "range": "± 707",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/8",
            "value": 41291,
            "range": "± 214",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/32",
            "value": 21823,
            "range": "± 93",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/128",
            "value": 14117,
            "range": "± 77",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/512",
            "value": 9951,
            "range": "± 27",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1024",
            "value": 9104,
            "range": "± 34",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/4096",
            "value": 15000,
            "range": "± 54",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1",
            "value": 880074,
            "range": "± 10044",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/8",
            "value": 248060,
            "range": "± 5583",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/32",
            "value": 196797,
            "range": "± 3856",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/128",
            "value": 166794,
            "range": "± 3326",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/512",
            "value": 160246,
            "range": "± 3001",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1024",
            "value": 158624,
            "range": "± 2108",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/4096",
            "value": 164286,
            "range": "± 2077",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/0",
            "value": 2166156,
            "range": "± 1993",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/1",
            "value": 2269265,
            "range": "± 8657",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/2",
            "value": 1290989,
            "range": "± 13141",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/4",
            "value": 791831,
            "range": "± 62082",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/8",
            "value": 865311,
            "range": "± 9080",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/0",
            "value": 460632,
            "range": "± 19385",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/1",
            "value": 842523,
            "range": "± 24099",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/2",
            "value": 502067,
            "range": "± 48899",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/4",
            "value": 357755,
            "range": "± 12850",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/8",
            "value": 349910,
            "range": "± 49230",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/inter4_intra4",
            "value": 414159,
            "range": "± 16053",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/1",
            "value": 213883,
            "range": "± 14531",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/2",
            "value": 225616,
            "range": "± 5378",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/4",
            "value": 206964,
            "range": "± 2687",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/8",
            "value": 202382,
            "range": "± 9090",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/16",
            "value": 202233,
            "range": "± 3799",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/1000",
            "value": 2759,
            "range": "± 27",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/1000",
            "value": 4929,
            "range": "± 9",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/10000",
            "value": 34468,
            "range": "± 245",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/10000",
            "value": 53819,
            "range": "± 266",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/100000",
            "value": 343935,
            "range": "± 5392",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/100000",
            "value": 583250,
            "range": "± 5597",
            "unit": "ns/iter"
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
        "date": 1792834247384,
        "tool": "cargo",
        "benches": [
          {
            "name": "batch_size/sequential/bs/1",
            "value": 132118,
            "range": "± 964",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/8",
            "value": 29333,
            "range": "± 216",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/32",
            "value": 15825,
            "range": "± 400",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/128",
            "value": 11556,
            "range": "± 417",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/512",
            "value": 6841,
            "range": "± 259",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1024",
            "value": 6072,
            "range": "± 63",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/4096",
            "value": 5325,
            "range": "± 41",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1",
            "value": 1358030,
            "range": "± 18007",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/8",
            "value": 266764,
            "range": "± 4062",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/32",
            "value": 162015,
            "range": "± 4324",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/128",
            "value": 110311,
            "range": "± 1642",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/512",
            "value": 86374,
            "range": "± 1304",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1024",
            "value": 86364,
            "range": "± 1361",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/4096",
            "value": 85847,
            "range": "± 3509",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/0",
            "value": 2166279,
            "range": "± 1990",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/1",
            "value": 2261365,
            "range": "± 5943",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/2",
            "value": 1262236,
            "range": "± 8206",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/4",
            "value": 746035,
            "range": "± 11310",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/8",
            "value": 843802,
            "range": "± 7763",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/0",
            "value": 651294,
            "range": "± 13835",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/1",
            "value": 1165582,
            "range": "± 3517",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/2",
            "value": 693707,
            "range": "± 6872",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/4",
            "value": 514836,
            "range": "± 23930",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/8",
            "value": 514452,
            "range": "± 11850",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/inter4_intra4",
            "value": 604426,
            "range": "± 17335",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/1",
            "value": 203925,
            "range": "± 10470",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/2",
            "value": 211838,
            "range": "± 4887",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/4",
            "value": 200001,
            "range": "± 11878",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/8",
            "value": 197622,
            "range": "± 1894",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/16",
            "value": 196357,
            "range": "± 1899",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/1000",
            "value": 1395,
            "range": "± 54",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/1000",
            "value": 3091,
            "range": "± 175",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/10000",
            "value": 18963,
            "range": "± 274",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/10000",
            "value": 32230,
            "range": "± 357",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/100000",
            "value": 193112,
            "range": "± 2681",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/100000",
            "value": 309445,
            "range": "± 4111",
            "unit": "ns/iter"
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
        "date": 1792834315746,
        "tool": "cargo",
        "benches": [
          {
            "name": "batch_size/sequential/bs/1",
            "value": 176277,
            "range": "± 3295",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/8",
            "value": 41366,
            "range": "± 353",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/32",
            "value": 21820,
            "range": "± 178",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/128",
            "value": 11998,
            "range": "± 84",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/512",
            "value": 8589,
            "range": "± 24",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1024",
            "value": 8688,
            "range": "± 26",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/4096",
            "value": 15768,
            "range": "± 51",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1",
            "value": 903993,
            "range": "± 14615",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/8",
            "value": 271986,
            "range": "± 4027",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/32",
            "value": 211815,
            "range": "± 3308",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/128",
            "value": 178659,
            "range": "± 2682",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/512",
            "value": 170952,
            "range": "± 2757",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1024",
            "value": 170759,
            "range": "± 2424",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/4096",
            "value": 175759,
            "range": "± 2713",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/0",
            "value": 2165753,
            "range": "± 34050",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/1",
            "value": 2266076,
            "range": "± 6433",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/2",
            "value": 1268040,
            "range": "± 19819",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/4",
            "value": 750453,
            "range": "± 11288",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/8",
            "value": 858331,
            "range": "± 39151",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/0",
            "value": 545860,
            "range": "± 2794",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/1",
            "value": 991529,
            "range": "± 2990",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/2",
            "value": 581302,
            "range": "± 7191",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/4",
            "value": 429335,
            "range": "± 13458",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/8",
            "value": 419161,
            "range": "± 7602",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/inter4_intra4",
            "value": 497397,
            "range": "± 16519",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/1",
            "value": 196486,
            "range": "± 15711",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/2",
            "value": 199077,
            "range": "± 5806",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/4",
            "value": 193401,
            "range": "± 10656",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/8",
            "value": 193230,
            "range": "± 3592",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/16",
            "value": 176957,
            "range": "± 7083",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/1000",
            "value": 2269,
            "range": "± 40",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/1000",
            "value": 4599,
            "range": "± 41",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/10000",
            "value": 28398,
            "range": "± 409",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/10000",
            "value": 48274,
            "range": "± 523",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/100000",
            "value": 301496,
            "range": "± 3163",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/100000",
            "value": 515001,
            "range": "± 8345",
            "unit": "ns/iter"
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
        "date": 1792834674123,
        "tool": "cargo",
        "benches": [
          {
            "name": "batch_size/sequential/bs/1",
            "value": 177242,
            "range": "± 3372",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/8",
            "value": 41584,
            "range": "± 111",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/32",
            "value": 24606,
            "range": "± 190",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/128",
            "value": 12651,
            "range": "± 81",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/512",
            "value": 8784,
            "range": "± 40",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1024",
            "value": 9739,
            "range": "± 30",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/4096",
            "value": 15769,
            "range": "± 217",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1",
            "value": 905683,
            "range": "± 7290",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/8",
            "value": 262906,
            "range": "± 2445",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/32",
            "value": 206815,
            "range": "± 2890",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/128",
            "value": 173484,
            "range": "± 2272",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/512",
            "value": 168551,
            "range": "± 3797",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1024",
            "value": 168227,
            "range": "± 2563",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/4096",
            "value": 174737,
            "range": "± 2400",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/0",
            "value": 2165898,
            "range": "± 43988",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/1",
            "value": 2265384,
            "range": "± 28580",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/2",
            "value": 1263856,
            "range": "± 20090",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/4",
            "value": 746377,
            "range": "± 20239",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/8",
            "value": 856319,
            "range": "± 8638",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/0",
            "value": 545796,
            "range": "± 2295",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/1",
            "value": 994181,
            "range": "± 2119",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/2",
            "value": 581416,
            "range": "± 20717",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/4",
            "value": 431083,
            "range": "± 39642",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/8",
            "value": 418799,
            "range": "± 7033",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/inter4_intra4",
            "value": 496890,
            "range": "± 15882",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/1",
            "value": 106363,
            "range": "± 3655",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/2",
            "value": 104802,
            "range": "± 1838",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/4",
            "value": 98644,
            "range": "± 1201",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/8",
            "value": 94002,
            "range": "± 1230",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/16",
            "value": 95970,
            "range": "± 995",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/1000",
            "value": 1427,
            "range": "± 111",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/1000",
            "value": 3219,
            "range": "± 56",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/10000",
            "value": 20736,
            "range": "± 357",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/10000",
            "value": 33849,
            "range": "± 480",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/100000",
            "value": 197894,
            "range": "± 4846",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/100000",
            "value": 329591,
            "range": "± 14385",
            "unit": "ns/iter"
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
        "date": 1792835805676,
        "tool": "cargo",
        "benches": [
          {
            "name": "batch_size/sequential/bs/1",
            "value": 97184,
            "range": "± 11230",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/8",
            "value": 23397,
            "range": "± 541",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/32",
            "value": 11588,
            "range": "± 392",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/128",
            "value": 8547,
            "range": "± 1453",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/512",
            "value": 3933,
            "range": "± 42",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1024",
            "value": 3098,
            "range": "± 116",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/4096",
            "value": 2086,
            "range": "± 28",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1",
            "value": 611040,
            "range": "± 22286",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/8",
            "value": 171334,
            "range": "± 2310",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/32",
            "value": 128427,
            "range": "± 4524",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/128",
            "value": 109158,
            "range": "± 8356",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/512",
            "value": 93173,
            "range": "± 5070",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1024",
            "value": 90070,
            "range": "± 2030",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/4096",
            "value": 86537,
            "range": "± 5811",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/0",
            "value": 2166181,
            "range": "± 5284",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/1",
            "value": 2311722,
            "range": "± 19462",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/2",
            "value": 1301150,
            "range": "± 16683",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/4",
            "value": 757303,
            "range": "± 13954",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/8",
            "value": 866710,
            "range": "± 17725",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/0",
            "value": 661372,
            "range": "± 11333",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/1",
            "value": 1187731,
            "range": "± 34770",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/2",
            "value": 706491,
            "range": "± 6880",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/4",
            "value": 552160,
            "range": "± 58525",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/8",
            "value": 561427,
            "range": "± 17976",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/inter4_intra4",
            "value": 643878,
            "range": "± 15685",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/1",
            "value": 117967,
            "range": "± 4479",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/2",
            "value": 113280,
            "range": "± 3197",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/4",
            "value": 110628,
            "range": "± 19681",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/8",
            "value": 100499,
            "range": "± 13805",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/16",
            "value": 104581,
            "range": "± 2358",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/1000",
            "value": 2615,
            "range": "± 21",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/1000",
            "value": 4757,
            "range": "± 331",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/10000",
            "value": 32845,
            "range": "± 599",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/10000",
            "value": 54338,
            "range": "± 195",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/100000",
            "value": 358068,
            "range": "± 11215",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/100000",
            "value": 563696,
            "range": "± 2411",
            "unit": "ns/iter"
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
        "date": 1792835862599,
        "tool": "cargo",
        "benches": [
          {
            "name": "batch_size/sequential/bs/1",
            "value": 177711,
            "range": "± 989",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/8",
            "value": 41285,
            "range": "± 766",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/32",
            "value": 21853,
            "range": "± 318",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/128",
            "value": 12818,
            "range": "± 729",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/512",
            "value": 8795,
            "range": "± 77",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1024",
            "value": 8971,
            "range": "± 51",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/4096",
            "value": 15745,
            "range": "± 38",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1",
            "value": 900714,
            "range": "± 8625",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/8",
            "value": 259074,
            "range": "± 3936",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/32",
            "value": 209060,
            "range": "± 2892",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/128",
            "value": 175704,
            "range": "± 9634",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/512",
            "value": 169160,
            "range": "± 2131",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1024",
            "value": 166876,
            "range": "± 2530",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/4096",
            "value": 176091,
            "range": "± 2668",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/0",
            "value": 1562962,
            "range": "± 35615",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/1",
            "value": 1636564,
            "range": "± 46502",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/2",
            "value": 889213,
            "range": "± 19800",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/4",
            "value": 490622,
            "range": "± 19573",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/8",
            "value": 591081,
            "range": "± 16097",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/0",
            "value": 661494,
            "range": "± 3200",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/1",
            "value": 1200690,
            "range": "± 12409",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/2",
            "value": 715831,
            "range": "± 17516",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/4",
            "value": 551360,
            "range": "± 17771",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/8",
            "value": 558307,
            "range": "± 15519",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/inter4_intra4",
            "value": 648440,
            "range": "± 17417",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/1",
            "value": 157021,
            "range": "± 5459",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/2",
            "value": 161557,
            "range": "± 4911",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/4",
            "value": 145343,
            "range": "± 3574",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/8",
            "value": 135740,
            "range": "± 5142",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/16",
            "value": 128551,
            "range": "± 2331",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/1000",
            "value": 2054,
            "range": "± 19",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/1000",
            "value": 3855,
            "range": "± 18",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/10000",
            "value": 22673,
            "range": "± 136",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/10000",
            "value": 43232,
            "range": "± 147",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/100000",
            "value": 242409,
            "range": "± 1210",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/100000",
            "value": 444026,
            "range": "± 1298",
            "unit": "ns/iter"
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
        "date": 1792836237482,
        "tool": "cargo",
        "benches": [
          {
            "name": "batch_size/sequential/bs/1",
            "value": 126256,
            "range": "± 1049",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/8",
            "value": 34467,
            "range": "± 431",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/32",
            "value": 17329,
            "range": "± 146",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/128",
            "value": 9564,
            "range": "± 254",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/512",
            "value": 5799,
            "range": "± 58",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1024",
            "value": 5136,
            "range": "± 74",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/4096",
            "value": 3841,
            "range": "± 16",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1",
            "value": 1047244,
            "range": "± 15553",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/8",
            "value": 261870,
            "range": "± 10790",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/32",
            "value": 155578,
            "range": "± 1807",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/128",
            "value": 127745,
            "range": "± 2165",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/512",
            "value": 102174,
            "range": "± 1587",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1024",
            "value": 101363,
            "range": "± 1637",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/4096",
            "value": 100093,
            "range": "± 1938",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/0",
            "value": 2159653,
            "range": "± 3282",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/1",
            "value": 2267500,
            "range": "± 36716",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/2",
            "value": 1263251,
            "range": "± 7160",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/4",
            "value": 739291,
            "range": "± 9898",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/8",
            "value": 810009,
            "range": "± 6851",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/0",
            "value": 652148,
            "range": "± 13537",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/1",
            "value": 1177406,
            "range": "± 13437",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/2",
            "value": 688483,
            "range": "± 8007",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/4",
            "value": 541980,
            "range": "± 9579",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/8",
            "value": 537091,
            "range": "± 9691",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/inter4_intra4",
            "value": 632310,
            "range": "± 15151",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/1",
            "value": 193084,
            "range": "± 7876",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/2",
            "value": 194768,
            "range": "± 3070",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/4",
            "value": 195454,
            "range": "± 17303",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/8",
            "value": 181252,
            "range": "± 4679",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/16",
            "value": 181706,
            "range": "± 6857",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/1000",
            "value": 1456,
            "range": "± 284",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/1000",
            "value": 2623,
            "range": "± 175",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/10000",
            "value": 14995,
            "range": "± 330",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/10000",
            "value": 29301,
            "range": "± 1211",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/100000",
            "value": 141499,
            "range": "± 3707",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/100000",
            "value": 285166,
            "range": "± 6589",
            "unit": "ns/iter"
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
        "date": 1792836585358,
        "tool": "cargo",
        "benches": [
          {
            "name": "batch_size/sequential/bs/1",
            "value": 153569,
            "range": "± 1214",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/8",
            "value": 44243,
            "range": "± 2515",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/32",
            "value": 21556,
            "range": "± 316",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/128",
            "value": 11477,
            "range": "± 135",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/512",
            "value": 6803,
            "range": "± 54",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1024",
            "value": 5515,
            "range": "± 15",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/4096",
            "value": 4632,
            "range": "± 16",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1",
            "value": 1117512,
            "range": "± 59615",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/8",
            "value": 312571,
            "range": "± 2673",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/32",
            "value": 198935,
            "range": "± 2926",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/128",
            "value": 171403,
            "range": "± 1772",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/512",
            "value": 140629,
            "range": "± 11075",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1024",
            "value": 138431,
            "range": "± 9869",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/4096",
            "value": 134986,
            "range": "± 1891",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/0",
            "value": 2157908,
            "range": "± 3394",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/1",
            "value": 2262319,
            "range": "± 15613",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/2",
            "value": 1262122,
            "range": "± 6700",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/4",
            "value": 744069,
            "range": "± 68619",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/8",
            "value": 808930,
            "range": "± 7859",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/0",
            "value": 431864,
            "range": "± 10335",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/1",
            "value": 821474,
            "range": "± 61794",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/2",
            "value": 480765,
            "range": "± 11608",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/4",
            "value": 336678,
            "range": "± 16744",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/8",
            "value": 321989,
            "range": "± 13579",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/inter4_intra4",
            "value": 372328,
            "range": "± 15913",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/1",
            "value": 192637,
            "range": "± 14626",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/2",
            "value": 197658,
            "range": "± 3476",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/4",
            "value": 190614,
            "range": "± 6711",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/8",
            "value": 169814,
            "range": "± 5398",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/16",
            "value": 180380,
            "range": "± 2746",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/1000",
            "value": 2794,
            "range": "± 18",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/1000",
            "value": 4831,
            "range": "± 138",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/10000",
            "value": 27271,
            "range": "± 153",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/10000",
            "value": 50297,
            "range": "± 974",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/100000",
            "value": 285848,
            "range": "± 5204",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/100000",
            "value": 537919,
            "range": "± 14324",
            "unit": "ns/iter"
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
        "date": 1792842749175,
        "tool": "cargo",
        "benches": [
          {
            "name": "batch_size/sequential/bs/1",
            "value": 153216,
            "range": "± 998",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/8",
            "value": 44734,
            "range": "± 289",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/32",
            "value": 23153,
            "range": "± 207",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/128",
            "value": 11753,
            "range": "± 71",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/512",
            "value": 7149,
            "range": "± 47",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1024",
            "value": 5962,
            "range": "± 26",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/4096",
            "value": 4674,
            "range": "± 7",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1",
            "value": 1126546,
            "range": "± 14081",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/8",
            "value": 314394,
            "range": "± 3705",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/32",
            "value": 201621,
            "range": "± 3687",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/128",
            "value": 174792,
            "range": "± 2676",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/512",
            "value": 143315,
            "range": "± 2312",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1024",
            "value": 141733,
            "range": "± 9395",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/4096",
            "value": 136839,
            "range": "± 5619",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/0",
            "value": 2158698,
            "range": "± 17104",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/1",
            "value": 2269908,
            "range": "± 12576",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/2",
            "value": 1264440,
            "range": "± 122501",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/4",
            "value": 742875,
            "range": "± 8101",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/8",
            "value": 812933,
            "range": "± 8527",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/0",
            "value": 648262,
            "range": "± 3011",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/1",
            "value": 1175879,
            "range": "± 29397",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/2",
            "value": 684083,
            "range": "± 22325",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/4",
            "value": 539240,
            "range": "± 12929",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/8",
            "value": 533898,
            "range": "± 38850",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/inter4_intra4",
            "value": 628253,
            "range": "± 13661",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/1",
            "value": 197247,
            "range": "± 10993",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/2",
            "value": 198968,
            "range": "± 10256",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/4",
            "value": 192968,
            "range": "± 11380",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/8",
            "value": 182338,
            "range": "± 3174",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/16",
            "value": 182393,
            "range": "± 4804",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/1000",
            "value": 2723,
            "range": "± 35",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/1000",
            "value": 4675,
            "range": "± 352",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/10000",
            "value": 28389,
            "range": "± 156",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/10000",
            "value": 48288,
            "range": "± 938",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/100000",
            "value": 294780,
            "range": "± 4289",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/100000",
            "value": 539033,
            "range": "± 4943",
            "unit": "ns/iter"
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
        "date": 1792868073515,
        "tool": "cargo",
        "benches": [
          {
            "name": "batch_size/sequential/bs/1",
            "value": 121661,
            "range": "± 708",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/8",
            "value": 34241,
            "range": "± 724",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/32",
            "value": 17915,
            "range": "± 250",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/128",
            "value": 9789,
            "range": "± 73",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/512",
            "value": 5685,
            "range": "± 47",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1024",
            "value": 4644,
            "range": "± 44",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/4096",
            "value": 3761,
            "range": "± 6",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1",
            "value": 1071627,
            "range": "± 38333",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/8",
            "value": 261740,
            "range": "± 2734",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/32",
            "value": 153535,
            "range": "± 2040",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/128",
            "value": 127303,
            "range": "± 1898",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/512",
            "value": 101089,
            "range": "± 10028",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1024",
            "value": 99469,
            "range": "± 1231",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/4096",
            "value": 99602,
            "range": "± 8169",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/0",
            "value": 2158460,
            "range": "± 11016",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/1",
            "value": 2264406,
            "range": "± 15782",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/2",
            "value": 1261461,
            "range": "± 19920",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/4",
            "value": 740942,
            "range": "± 7483",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/8",
            "value": 810905,
            "range": "± 73178",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/0",
            "value": 457466,
            "range": "± 6325",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/1",
            "value": 844920,
            "range": "± 24916",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/2",
            "value": 484277,
            "range": "± 17612",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/4",
            "value": 352339,
            "range": "± 20850",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/8",
            "value": 322433,
            "range": "± 6281",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/inter4_intra4",
            "value": 387516,
            "range": "± 15336",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/1",
            "value": 134223,
            "range": "± 2114",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/2",
            "value": 133543,
            "range": "± 3804",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/4",
            "value": 134519,
            "range": "± 3717",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/8",
            "value": 119325,
            "range": "± 6469",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/16",
            "value": 118005,
            "range": "± 1630",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/0",
            "value": 139146355,
            "range": "± 1610584",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/2",
            "value": 67620891,
            "range": "± 2345281",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/4",
            "value": 25891094,
            "range": "± 6720727",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/8",
            "value": 42323396,
            "range": "± 1654351",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/4",
            "value": 266378402,
            "range": "± 530874",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/16",
            "value": 67421957,
            "range": "± 113973",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/64",
            "value": 17938345,
            "range": "± 324563",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/1000",
            "value": 2752,
            "range": "± 130",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/1000",
            "value": 4927,
            "range": "± 98",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/10000",
            "value": 26630,
            "range": "± 208",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/10000",
            "value": 50866,
            "range": "± 3123",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/100000",
            "value": 299171,
            "range": "± 3049",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/100000",
            "value": 544163,
            "range": "± 4005",
            "unit": "ns/iter"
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
        "date": 1792870526396,
        "tool": "cargo",
        "benches": [
          {
            "name": "batch_size/sequential/bs/1",
            "value": 127076,
            "range": "± 2791",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/8",
            "value": 33850,
            "range": "± 366",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/32",
            "value": 18114,
            "range": "± 160",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/128",
            "value": 9541,
            "range": "± 134",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/512",
            "value": 5800,
            "range": "± 49",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1024",
            "value": 4807,
            "range": "± 9",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/4096",
            "value": 3831,
            "range": "± 5",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1",
            "value": 1051493,
            "range": "± 13640",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/8",
            "value": 260651,
            "range": "± 2456",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/32",
            "value": 153517,
            "range": "± 4638",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/128",
            "value": 125822,
            "range": "± 1598",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/512",
            "value": 101538,
            "range": "± 1496",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1024",
            "value": 99864,
            "range": "± 1510",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/4096",
            "value": 99132,
            "range": "± 1580",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/0",
            "value": 1671168,
            "range": "± 42641",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/1",
            "value": 1772008,
            "range": "± 24343",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/2",
            "value": 941923,
            "range": "± 22523",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/4",
            "value": 521844,
            "range": "± 11419",
            "unit": "ns/iter"
          },
          {
            "name": "inter_workers/num_workers/8",
            "value": 594332,
            "range": "± 12010",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/0",
            "value": 651722,
            "range": "± 7598",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/1",
            "value": 1177356,
            "range": "± 14152",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/2",
            "value": 687647,
            "range": "± 12298",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/4",
            "value": 546969,
            "range": "± 9553",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/intra_workers/8",
            "value": 535213,
            "range": "± 8928",
            "unit": "ns/iter"
          },
          {
            "name": "intra_workers/inter4_intra4",
            "value": 636193,
            "range": "± 19997",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/1",
            "value": 117955,
            "range": "± 7598",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/2",
            "value": 114152,
            "range": "± 6771",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/4",
            "value": 112951,
            "range": "± 3485",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/8",
            "value": 100345,
            "range": "± 3517",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/16",
            "value": 97279,
            "range": "± 4117",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/0",
            "value": 112207011,
            "range": "± 1553143",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/2",
            "value": 54816983,
            "range": "± 852736",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/4",
            "value": 21695206,
            "range": "± 538868",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/8",
            "value": 32944878,
            "range": "± 1554494",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/4",
            "value": 264585079,
            "range": "± 568685",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/16",
            "value": 66835271,
            "range": "± 35058",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/64",
            "value": 17470683,
            "range": "± 34727",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/1000",
            "value": 2704,
            "range": "± 58",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/1000",
            "value": 4915,
            "range": "± 256",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/10000",
            "value": 26373,
            "range": "± 87",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/10000",
            "value": 51246,
            "range": "± 154",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/100000",
            "value": 304159,
            "range": "± 4956",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/100000",
            "value": 541630,
            "range": "± 8072",
            "unit": "ns/iter"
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
        "date": 1792876005034,
        "tool": "cargo",
        "benches": [
          {
            "name": "batch_size/sequential/bs/1",
            "value": 158482,
            "range": "± 450",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/8",
            "value": 44421,
            "range": "± 374",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/32",
            "value": 23725,
            "range": "± 124",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/128",
            "value": 11303,
            "range": "± 40",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/512",
            "value": 6698,
            "range": "± 33",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1024",
            "value": 5756,
            "range": "± 23",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/4096",
            "value": 4651,
            "range": "± 22",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1",
            "value": 1462072,
            "range": "± 140997",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/8",
            "value": 143854,
            "range": "± 4937",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/32",
            "value": 39587,
            "range": "± 1362",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/128",
            "value": 16145,
            "range": "± 3019",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/512",
            "value": 9620,
            "range": "± 1027",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1024",
            "value": 9029,
            "range": "± 1504",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/4096",
            "value": 12508,
            "range": "± 1624",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items1",
            "value": 4997881,
            "range": "± 16174",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w1_items1",
            "value": 5027287,
            "range": "± 20339",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items2",
            "value": 2565425,
            "range": "± 11663",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items4",
            "value": 1316669,
            "range": "± 32360",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w1_items4",
            "value": 1418882,
            "range": "± 166886",
            "unit": "ns/iter"
          },
          {
            "name": "items_in_parallel/w1_items1",
            "value": 15928381,
            "range": "± 624510",
            "unit": "ns/iter"
          },
          {
            "name": "items_in_parallel/w1_items2",
            "value": 8047188,
            "range": "± 186492",
            "unit": "ns/iter"
          },
          {
            "name": "items_in_parallel/w1_items4",
            "value": 4407670,
            "range": "± 529589",
            "unit": "ns/iter"
          },
          {
            "name": "items_in_parallel/w2_items2",
            "value": 4277783,
            "range": "± 246576",
            "unit": "ns/iter"
          },
          {
            "name": "items_in_parallel/w4_items1",
            "value": 8473602,
            "range": "± 191754",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/0",
            "value": 29756850,
            "range": "± 340577",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/1",
            "value": 29953531,
            "range": "± 334561",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/2",
            "value": 15099276,
            "range": "± 44353",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/4",
            "value": 7705318,
            "range": "± 302545",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/sequential",
            "value": 14972783,
            "range": "± 83346",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/1",
            "value": 5667922,
            "range": "± 3092",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/2",
            "value": 5667198,
            "range": "± 26073",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/4",
            "value": 5665625,
            "range": "± 5748",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/8",
            "value": 5668804,
            "range": "± 12930",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/0",
            "value": 135722902,
            "range": "± 1629873",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/1",
            "value": 123738398,
            "range": "± 1899653",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/2",
            "value": 66319838,
            "range": "± 1954301",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/4",
            "value": 25441513,
            "range": "± 245541",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/4",
            "value": 265031713,
            "range": "± 175128",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/16",
            "value": 79637683,
            "range": "± 1858690",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/64",
            "value": 21670314,
            "range": "± 607469",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/1000",
            "value": 2765,
            "range": "± 27",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/1000",
            "value": 4931,
            "range": "± 110",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/10000",
            "value": 29804,
            "range": "± 338",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/10000",
            "value": 50847,
            "range": "± 555",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/100000",
            "value": 294748,
            "range": "± 6994",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/100000",
            "value": 554262,
            "range": "± 6256",
            "unit": "ns/iter"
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
        "date": 1792925559917,
        "tool": "cargo",
        "benches": [
          {
            "name": "batch_size/sequential/bs/1",
            "value": 155597,
            "range": "± 1422",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/8",
            "value": 45047,
            "range": "± 249",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/32",
            "value": 21942,
            "range": "± 94",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/128",
            "value": 12127,
            "range": "± 89",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/512",
            "value": 6979,
            "range": "± 99",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1024",
            "value": 5750,
            "range": "± 13",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/4096",
            "value": 4823,
            "range": "± 12",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1",
            "value": 1405346,
            "range": "± 135454",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/8",
            "value": 143613,
            "range": "± 3541",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/32",
            "value": 39593,
            "range": "± 1609",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/128",
            "value": 15911,
            "range": "± 3619",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/512",
            "value": 10603,
            "range": "± 2828",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1024",
            "value": 9360,
            "range": "± 2343",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/4096",
            "value": 12174,
            "range": "± 1641",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items1",
            "value": 5643996,
            "range": "± 1962",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w1_items1",
            "value": 5678067,
            "range": "± 12056",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items2",
            "value": 2870741,
            "range": "± 7762",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items4",
            "value": 1462692,
            "range": "± 55676",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w1_items4",
            "value": 1504214,
            "range": "± 26136",
            "unit": "ns/iter"
          },
          {
            "name": "items_in_parallel/w1_items1",
            "value": 17572469,
            "range": "± 9458",
            "unit": "ns/iter"
          },
          {
            "name": "items_in_parallel/w1_items2",
            "value": 8842895,
            "range": "± 7555",
            "unit": "ns/iter"
          },
          {
            "name": "items_in_parallel/w1_items4",
            "value": 4617092,
            "range": "± 183391",
            "unit": "ns/iter"
          },
          {
            "name": "items_in_parallel/w2_items2",
            "value": 4607925,
            "range": "± 367035",
            "unit": "ns/iter"
          },
          {
            "name": "items_in_parallel/w4_items1",
            "value": 8812598,
            "range": "± 6181",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/0",
            "value": 35018689,
            "range": "± 15956",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/1",
            "value": 35207682,
            "range": "± 67231",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/2",
            "value": 17612650,
            "range": "± 49765",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/4",
            "value": 9157853,
            "range": "± 362398",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/sequential",
            "value": 14978766,
            "range": "± 68504",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/1",
            "value": 5669946,
            "range": "± 16331",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/2",
            "value": 5669295,
            "range": "± 17971",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/4",
            "value": 5670128,
            "range": "± 5655",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/8",
            "value": 5669017,
            "range": "± 3230",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/0",
            "value": 27781393,
            "range": "± 491907",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/1",
            "value": 30268474,
            "range": "± 633271",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/2",
            "value": 15301014,
            "range": "± 107086",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/4",
            "value": 11291995,
            "range": "± 889243",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/4",
            "value": 263940971,
            "range": "± 95211",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/16",
            "value": 77926571,
            "range": "± 2500633",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/64",
            "value": 20836786,
            "range": "± 337356",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/1000",
            "value": 1580,
            "range": "± 183",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/1000",
            "value": 2748,
            "range": "± 47",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/10000",
            "value": 15027,
            "range": "± 781",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/10000",
            "value": 26703,
            "range": "± 620",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/100000",
            "value": 147860,
            "range": "± 8785",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/100000",
            "value": 282091,
            "range": "± 8619",
            "unit": "ns/iter"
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
        "date": 1792939851192,
        "tool": "cargo",
        "benches": [
          {
            "name": "batch_size/sequential/bs/1",
            "value": 85261,
            "range": "± 4559",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/8",
            "value": 24977,
            "range": "± 2348",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/32",
            "value": 11838,
            "range": "± 1294",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/128",
            "value": 6063,
            "range": "± 70",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/512",
            "value": 3489,
            "range": "± 36",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1024",
            "value": 2866,
            "range": "± 172",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/4096",
            "value": 2007,
            "range": "± 79",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1",
            "value": 1244601,
            "range": "± 59758",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/8",
            "value": 119568,
            "range": "± 6244",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/32",
            "value": 27968,
            "range": "± 771",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/128",
            "value": 10939,
            "range": "± 1190",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/512",
            "value": 6551,
            "range": "± 1578",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1024",
            "value": 5761,
            "range": "± 1362",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/4096",
            "value": 7163,
            "range": "± 463",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items1",
            "value": 3744410,
            "range": "± 103593",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w1_items1",
            "value": 3797427,
            "range": "± 18892",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items2",
            "value": 1906497,
            "range": "± 161103",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items4",
            "value": 969979,
            "range": "± 27877",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w1_items4",
            "value": 965599,
            "range": "± 42036",
            "unit": "ns/iter"
          },
          {
            "name": "items_in_parallel/w1_items1",
            "value": 21532002,
            "range": "± 124019",
            "unit": "ns/iter"
          },
          {
            "name": "items_in_parallel/w1_items2",
            "value": 10905509,
            "range": "± 47623",
            "unit": "ns/iter"
          },
          {
            "name": "items_in_parallel/w1_items4",
            "value": 5519364,
            "range": "± 112075",
            "unit": "ns/iter"
          },
          {
            "name": "items_in_parallel/w2_items2",
            "value": 5562103,
            "range": "± 147459",
            "unit": "ns/iter"
          },
          {
            "name": "items_in_parallel/w4_items1",
            "value": 10890883,
            "range": "± 58310",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/0",
            "value": 39987110,
            "range": "± 241497",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/1",
            "value": 40285839,
            "range": "± 131732",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/2",
            "value": 20178683,
            "range": "± 31717",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/4",
            "value": 10470216,
            "range": "± 919316",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/sequential",
            "value": 11209631,
            "range": "± 116740",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/1",
            "value": 4276158,
            "range": "± 69859",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/2",
            "value": 4133533,
            "range": "± 145076",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/4",
            "value": 4233998,
            "range": "± 97166",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/8",
            "value": 4159119,
            "range": "± 94462",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/0",
            "value": 30394724,
            "range": "± 191611",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/1",
            "value": 30885095,
            "range": "± 683276",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/2",
            "value": 16352525,
            "range": "± 569089",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/4",
            "value": 11956685,
            "range": "± 448083",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/4",
            "value": 264023624,
            "range": "± 86879",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/16",
            "value": 79711346,
            "range": "± 3085777",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/64",
            "value": 20896541,
            "range": "± 237873",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/1000",
            "value": 2817,
            "range": "± 90",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/1000",
            "value": 5165,
            "range": "± 10",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/10000",
            "value": 29446,
            "range": "± 1036",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/10000",
            "value": 50134,
            "range": "± 321",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/100000",
            "value": 315616,
            "range": "± 2316",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/100000",
            "value": 559184,
            "range": "± 5038",
            "unit": "ns/iter"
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
        "date": 1792940038295,
        "tool": "cargo",
        "benches": [
          {
            "name": "batch_size/sequential/bs/1",
            "value": 161505,
            "range": "± 559",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/8",
            "value": 46504,
            "range": "± 1465",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/32",
            "value": 22234,
            "range": "± 97",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/128",
            "value": 11693,
            "range": "± 41",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/512",
            "value": 7265,
            "range": "± 153",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1024",
            "value": 5951,
            "range": "± 16",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/4096",
            "value": 4848,
            "range": "± 9",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1",
            "value": 1407965,
            "range": "± 111887",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/8",
            "value": 143687,
            "range": "± 5008",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/32",
            "value": 39193,
            "range": "± 2057",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/128",
            "value": 16364,
            "range": "± 4095",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/512",
            "value": 11477,
            "range": "± 3500",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1024",
            "value": 9354,
            "range": "± 2659",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/4096",
            "value": 11734,
            "range": "± 1033",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items1",
            "value": 4997546,
            "range": "± 5048",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w1_items1",
            "value": 5028577,
            "range": "± 13070",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items2",
            "value": 2559457,
            "range": "± 2904",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items4",
            "value": 1311671,
            "range": "± 31105",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w1_items4",
            "value": 1395470,
            "range": "± 136350",
            "unit": "ns/iter"
          },
          {
            "name": "items_in_parallel/w1_items1",
            "value": 20056187,
            "range": "± 24095",
            "unit": "ns/iter"
          },
          {
            "name": "items_in_parallel/w1_items2",
            "value": 10113973,
            "range": "± 62647",
            "unit": "ns/iter"
          },
          {
            "name": "items_in_parallel/w1_items4",
            "value": 5408780,
            "range": "± 486608",
            "unit": "ns/iter"
          },
          {
            "name": "items_in_parallel/w2_items2",
            "value": 5235862,
            "range": "± 449308",
            "unit": "ns/iter"
          },
          {
            "name": "items_in_parallel/w4_items1",
            "value": 10100282,
            "range": "± 16131",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/0",
            "value": 39982981,
            "range": "± 211658",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/1",
            "value": 40191601,
            "range": "± 656292",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/2",
            "value": 20192948,
            "range": "± 25375",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/4",
            "value": 10389610,
            "range": "± 521912",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/sequential",
            "value": 14978212,
            "range": "± 5943",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/1",
            "value": 5669873,
            "range": "± 7895",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/2",
            "value": 5670091,
            "range": "± 43676",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/4",
            "value": 5668521,
            "range": "± 8070",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/8",
            "value": 5670862,
            "range": "± 24624",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/0",
            "value": 25106881,
            "range": "± 535757",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/1",
            "value": 26789387,
            "range": "± 697034",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/2",
            "value": 14862012,
            "range": "± 313844",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/4",
            "value": 11248888,
            "range": "± 385188",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/4",
            "value": 263986535,
            "range": "± 154917",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/16",
            "value": 77804308,
            "range": "± 3516272",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/64",
            "value": 20848790,
            "range": "± 697507",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/1000",
            "value": 1728,
            "range": "± 40",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/1000",
            "value": 2992,
            "range": "± 40",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/10000",
            "value": 15306,
            "range": "± 692",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/10000",
            "value": 28419,
            "range": "± 341",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/100000",
            "value": 150030,
            "range": "± 24767",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/100000",
            "value": 290638,
            "range": "± 6378",
            "unit": "ns/iter"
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
        "date": 1794238269969,
        "tool": "cargo",
        "benches": [
          {
            "name": "async_http/futures/w1_c64",
            "value": 106214838,
            "range": "± 1107057",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w1_c64",
            "value": 106375810,
            "range": "± 942443",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/futures/w2_c32",
            "value": 101959228,
            "range": "± 982010",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w2_c32",
            "value": 111716539,
            "range": "± 7321968",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/futures/w4_c16",
            "value": 99023895,
            "range": "± 659206",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w4_c16",
            "value": 119772887,
            "range": "± 14399130",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/futures/w8_c1",
            "value": 723988802,
            "range": "± 2750086",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w8_c1",
            "value": 727498367,
            "range": "± 2223840",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1",
            "value": 160487,
            "range": "± 4060",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/8",
            "value": 46253,
            "range": "± 195",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/32",
            "value": 24284,
            "range": "± 191",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/128",
            "value": 12561,
            "range": "± 58",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/512",
            "value": 7117,
            "range": "± 147",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1024",
            "value": 6002,
            "range": "± 42",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/4096",
            "value": 4879,
            "range": "± 11",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1",
            "value": 1239150,
            "range": "± 85036",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/8",
            "value": 140807,
            "range": "± 3234",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/32",
            "value": 45401,
            "range": "± 1372",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/128",
            "value": 27114,
            "range": "± 1287",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/512",
            "value": 20921,
            "range": "± 636",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1024",
            "value": 23449,
            "range": "± 412",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/4096",
            "value": 14779,
            "range": "± 408",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items1",
            "value": 5643839,
            "range": "± 4917",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w1_items1",
            "value": 5679962,
            "range": "± 11736",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items2",
            "value": 2869303,
            "range": "± 7349",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items4",
            "value": 1470198,
            "range": "± 101492",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w1_items4",
            "value": 1491150,
            "range": "± 75894",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w1_items1",
            "value": 14270207,
            "range": "± 14875",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w1_items2",
            "value": 7176333,
            "range": "± 8055",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w1_items4",
            "value": 3732820,
            "range": "± 131565",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w2_items2",
            "value": 3672551,
            "range": "± 190795",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w4_items1",
            "value": 7153739,
            "range": "± 616389",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/0",
            "value": 35020183,
            "range": "± 4766",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/1",
            "value": 35161502,
            "range": "± 43977",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/2",
            "value": 17620102,
            "range": "± 23561",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/4",
            "value": 9128447,
            "range": "± 235946",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/sequential",
            "value": 13120623,
            "range": "± 4097",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/1",
            "value": 4954604,
            "range": "± 2843",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/2",
            "value": 4954029,
            "range": "± 2562",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/4",
            "value": 4954450,
            "range": "± 4837",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/8",
            "value": 4953966,
            "range": "± 3135",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/0",
            "value": 35252744,
            "range": "± 126332",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/1",
            "value": 36598000,
            "range": "± 714420",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/2",
            "value": 18033488,
            "range": "± 315211",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/4",
            "value": 13588272,
            "range": "± 429348",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/4",
            "value": 264282629,
            "range": "± 204710",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/16",
            "value": 78315623,
            "range": "± 2970999",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/64",
            "value": 20748149,
            "range": "± 402044",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/1000",
            "value": 1776,
            "range": "± 133",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/1000",
            "value": 3250,
            "range": "± 84",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/10000",
            "value": 16455,
            "range": "± 818",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/10000",
            "value": 30921,
            "range": "± 2696",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/100000",
            "value": 151780,
            "range": "± 14089",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/100000",
            "value": 296812,
            "range": "± 15333",
            "unit": "ns/iter"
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
        "date": 1794239237926,
        "tool": "cargo",
        "benches": [
          {
            "name": "async_http/futures/w1_c64",
            "value": 111272519,
            "range": "± 3905355",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w1_c64",
            "value": 109713661,
            "range": "± 1599764",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/futures/w2_c32",
            "value": 104233485,
            "range": "± 1005259",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w2_c32",
            "value": 112889324,
            "range": "± 8483707",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/futures/w4_c16",
            "value": 101586887,
            "range": "± 1277721",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w4_c16",
            "value": 122927228,
            "range": "± 11343059",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/futures/w8_c1",
            "value": 729850431,
            "range": "± 3066635",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w8_c1",
            "value": 733866145,
            "range": "± 3155591",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1",
            "value": 89720,
            "range": "± 1408",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/8",
            "value": 24557,
            "range": "± 229",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/32",
            "value": 12821,
            "range": "± 1485",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/128",
            "value": 6673,
            "range": "± 255",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/512",
            "value": 3567,
            "range": "± 205",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1024",
            "value": 3163,
            "range": "± 133",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/4096",
            "value": 2333,
            "range": "± 47",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1",
            "value": 1114705,
            "range": "± 98511",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/8",
            "value": 105811,
            "range": "± 3569",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/32",
            "value": 26509,
            "range": "± 805",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/128",
            "value": 13227,
            "range": "± 1038",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/512",
            "value": 11073,
            "range": "± 833",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1024",
            "value": 12020,
            "range": "± 563",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/4096",
            "value": 6683,
            "range": "± 339",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items1",
            "value": 4044734,
            "range": "± 90249",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w1_items1",
            "value": 4049556,
            "range": "± 121522",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items2",
            "value": 2063967,
            "range": "± 53417",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items4",
            "value": 1021484,
            "range": "± 23339",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w1_items4",
            "value": 1041119,
            "range": "± 23347",
            "unit": "ns/iter"
          },
          {
            "name": "image_item/decode_pad_float_normalize",
            "value": 405354,
            "range": "± 9520",
            "unit": "ns/iter"
          },
          {
            "name": "image_item/decode",
            "value": 269910,
            "range": "± 4180",
            "unit": "ns/iter"
          },
          {
            "name": "image_collate/f32_64x3x224x224/NCHW_buffers0",
            "value": 13920352,
            "range": "± 1380589",
            "unit": "ns/iter"
          },
          {
            "name": "image_collate/f32_64x3x224x224/NCHW_buffers4",
            "value": 1530964,
            "range": "± 192756",
            "unit": "ns/iter"
          },
          {
            "name": "image_collate/f32_64x3x224x224/NHWC_buffers0",
            "value": 17352945,
            "range": "± 392007",
            "unit": "ns/iter"
          },
          {
            "name": "image_loader/png_224_f32_nchw/w1_buffers0",
            "value": 231930008,
            "range": "± 2551923",
            "unit": "ns/iter"
          },
          {
            "name": "image_loader/png_224_f32_nchw/w1_buffers8",
            "value": 142974768,
            "range": "± 1886923",
            "unit": "ns/iter"
          },
          {
            "name": "image_loader/png_224_f32_nchw/w4_buffers0",
            "value": 150816942,
            "range": "± 2631503",
            "unit": "ns/iter"
          },
          {
            "name": "image_loader/png_224_f32_nchw/w4_buffers8",
            "value": 122303520,
            "range": "± 3248993",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w1_items1",
            "value": 15589233,
            "range": "± 233023",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w1_items2",
            "value": 7587573,
            "range": "± 116822",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w1_items4",
            "value": 4065746,
            "range": "± 229134",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w2_items2",
            "value": 3967575,
            "range": "± 153124",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w4_items1",
            "value": 7677533,
            "range": "± 110745",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/0",
            "value": 38517560,
            "range": "± 220515",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/1",
            "value": 38845594,
            "range": "± 355119",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/2",
            "value": 19474529,
            "range": "± 176274",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/4",
            "value": 10192976,
            "range": "± 868527",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/sequential",
            "value": 10673436,
            "range": "± 603640",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/1",
            "value": 4031161,
            "range": "± 120738",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/2",
            "value": 4058641,
            "range": "± 42993",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/4",
            "value": 4041275,
            "range": "± 130661",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/8",
            "value": 4031364,
            "range": "± 22963",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/0",
            "value": 34577518,
            "range": "± 543650",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/1",
            "value": 36472119,
            "range": "± 919913",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/2",
            "value": 19003756,
            "range": "± 286104",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/4",
            "value": 14139126,
            "range": "± 289329",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/4",
            "value": 264370232,
            "range": "± 116609",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/16",
            "value": 80144911,
            "range": "± 3395231",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/64",
            "value": 20451089,
            "range": "± 504298",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/1000",
            "value": 3056,
            "range": "± 13",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/1000",
            "value": 5279,
            "range": "± 17",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/10000",
            "value": 29327,
            "range": "± 87",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/10000",
            "value": 51487,
            "range": "± 849",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/100000",
            "value": 288015,
            "range": "± 1323",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/100000",
            "value": 529752,
            "range": "± 3217",
            "unit": "ns/iter"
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
        "date": 1794241533810,
        "tool": "cargo",
        "benches": [
          {
            "name": "async_http/futures/w1_c64",
            "value": 106610079,
            "range": "± 1549561",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w1_c64",
            "value": 105894054,
            "range": "± 973877",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/futures/w2_c32",
            "value": 101461927,
            "range": "± 390277",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w2_c32",
            "value": 101359536,
            "range": "± 11079049",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/futures/w4_c16",
            "value": 99510432,
            "range": "± 646497",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w4_c16",
            "value": 120934234,
            "range": "± 13013232",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/futures/w8_c1",
            "value": 724049201,
            "range": "± 2735150",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w8_c1",
            "value": 727732232,
            "range": "± 2204971",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1",
            "value": 159991,
            "range": "± 2631",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/8",
            "value": 46084,
            "range": "± 1325",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/32",
            "value": 24228,
            "range": "± 262",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/128",
            "value": 12581,
            "range": "± 36",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/512",
            "value": 7074,
            "range": "± 13",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1024",
            "value": 5982,
            "range": "± 43",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/4096",
            "value": 4884,
            "range": "± 35",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1",
            "value": 1251791,
            "range": "± 88075",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/8",
            "value": 139819,
            "range": "± 3377",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/32",
            "value": 45185,
            "range": "± 1418",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/128",
            "value": 26376,
            "range": "± 1116",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/512",
            "value": 20354,
            "range": "± 508",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1024",
            "value": 22489,
            "range": "± 1191",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/4096",
            "value": 14540,
            "range": "± 507",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items1",
            "value": 4994517,
            "range": "± 10573",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w1_items1",
            "value": 5019815,
            "range": "± 21669",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items2",
            "value": 2563922,
            "range": "± 4466",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items4",
            "value": 1315458,
            "range": "± 25465",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w1_items4",
            "value": 1355206,
            "range": "± 53502",
            "unit": "ns/iter"
          },
          {
            "name": "image_item/decode_pad_float_normalize",
            "value": 671650,
            "range": "± 7202",
            "unit": "ns/iter"
          },
          {
            "name": "image_item/decode",
            "value": 410533,
            "range": "± 1814",
            "unit": "ns/iter"
          },
          {
            "name": "image_collate/f32_64x3x224x224/NCHW_buffers0",
            "value": 20225908,
            "range": "± 1607058",
            "unit": "ns/iter"
          },
          {
            "name": "image_collate/f32_64x3x224x224/NCHW_buffers4",
            "value": 5690880,
            "range": "± 156653",
            "unit": "ns/iter"
          },
          {
            "name": "image_collate/f32_64x3x224x224/NHWC_buffers0",
            "value": 22213685,
            "range": "± 329420",
            "unit": "ns/iter"
          },
          {
            "name": "image_loader/png_224_f32_nchw/w1_buffers0",
            "value": 375289192,
            "range": "± 6060421",
            "unit": "ns/iter"
          },
          {
            "name": "image_loader/png_224_f32_nchw/w1_buffers8",
            "value": 278398894,
            "range": "± 1962616",
            "unit": "ns/iter"
          },
          {
            "name": "image_loader/png_224_f32_nchw/w4_buffers0",
            "value": 273446287,
            "range": "± 1850317",
            "unit": "ns/iter"
          },
          {
            "name": "image_loader/png_224_f32_nchw/w4_buffers8",
            "value": 237588954,
            "range": "± 3028109",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w1_items1",
            "value": 20012801,
            "range": "± 19886",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w1_items2",
            "value": 10102598,
            "range": "± 12544",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w1_items4",
            "value": 5214919,
            "range": "± 313080",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w2_items2",
            "value": 5243881,
            "range": "± 428211",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w4_items1",
            "value": 10082705,
            "range": "± 10940",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/0",
            "value": 43029870,
            "range": "± 106722",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/1",
            "value": 43298862,
            "range": "± 134726",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/2",
            "value": 21807246,
            "range": "± 116493",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/4",
            "value": 11254472,
            "range": "± 398312",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/sequential",
            "value": 14951145,
            "range": "± 4929",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/1",
            "value": 5654485,
            "range": "± 12409",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/2",
            "value": 5652735,
            "range": "± 30713",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/4",
            "value": 5653620,
            "range": "± 38266",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/8",
            "value": 5651106,
            "range": "± 9750",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/0",
            "value": 34231347,
            "range": "± 509640",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/1",
            "value": 36667825,
            "range": "± 555927",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/2",
            "value": 18133400,
            "range": "± 119530",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/4",
            "value": 12741451,
            "range": "± 89420",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/4",
            "value": 264172418,
            "range": "± 91520",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/16",
            "value": 79294651,
            "range": "± 2560571",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/64",
            "value": 20776953,
            "range": "± 342796",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/1000",
            "value": 1879,
            "range": "± 88",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/1000",
            "value": 3419,
            "range": "± 75",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/10000",
            "value": 19129,
            "range": "± 93",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/10000",
            "value": 34401,
            "range": "± 1524",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/100000",
            "value": 183814,
            "range": "± 1457",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/100000",
            "value": 343189,
            "range": "± 21172",
            "unit": "ns/iter"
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
        "date": 1794260505804,
        "tool": "cargo",
        "benches": [
          {
            "name": "async_http/futures/w1_c64",
            "value": 102318192,
            "range": "± 1473662",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w1_c64",
            "value": 102713533,
            "range": "± 576187",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/futures/w2_c32",
            "value": 98228805,
            "range": "± 670282",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w2_c32",
            "value": 109587096,
            "range": "± 11981856",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/futures/w4_c16",
            "value": 97012367,
            "range": "± 640491",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w4_c16",
            "value": 118660249,
            "range": "± 14932207",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/futures/w8_c1",
            "value": 719894653,
            "range": "± 2629680",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w8_c1",
            "value": 723002152,
            "range": "± 2177412",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1",
            "value": 163883,
            "range": "± 5045",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/8",
            "value": 45901,
            "range": "± 342",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/32",
            "value": 22445,
            "range": "± 311",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/128",
            "value": 12712,
            "range": "± 41",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/512",
            "value": 7138,
            "range": "± 45",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1024",
            "value": 6059,
            "range": "± 26",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/4096",
            "value": 4895,
            "range": "± 29",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1",
            "value": 1227129,
            "range": "± 107960",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/8",
            "value": 140081,
            "range": "± 3456",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/32",
            "value": 45223,
            "range": "± 1463",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/128",
            "value": 26864,
            "range": "± 1400",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/512",
            "value": 20434,
            "range": "± 801",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1024",
            "value": 22719,
            "range": "± 504",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/4096",
            "value": 14429,
            "range": "± 321",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items1",
            "value": 4992094,
            "range": "± 3743",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w1_items1",
            "value": 5020031,
            "range": "± 15219",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items2",
            "value": 2556712,
            "range": "± 10917",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items4",
            "value": 1313485,
            "range": "± 28595",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w1_items4",
            "value": 1351476,
            "range": "± 79174",
            "unit": "ns/iter"
          },
          {
            "name": "image_item/decode_pad_float_normalize",
            "value": 669391,
            "range": "± 9675",
            "unit": "ns/iter"
          },
          {
            "name": "image_item/decode",
            "value": 442323,
            "range": "± 3507",
            "unit": "ns/iter"
          },
          {
            "name": "image_collate/f32_64x3x224x224/NCHW_buffers0",
            "value": 19956283,
            "range": "± 1002556",
            "unit": "ns/iter"
          },
          {
            "name": "image_collate/f32_64x3x224x224/NCHW_buffers4",
            "value": 2972736,
            "range": "± 107636",
            "unit": "ns/iter"
          },
          {
            "name": "image_collate/f32_64x3x224x224/NHWC_buffers0",
            "value": 21472356,
            "range": "± 222320",
            "unit": "ns/iter"
          },
          {
            "name": "image_loader/png_224_f32_nchw/w1_buffers0",
            "value": 359234378,
            "range": "± 524182",
            "unit": "ns/iter"
          },
          {
            "name": "image_loader/png_224_f32_nchw/w1_buffers8",
            "value": 239627406,
            "range": "± 1967548",
            "unit": "ns/iter"
          },
          {
            "name": "image_loader/png_224_f32_nchw/w4_buffers0",
            "value": 255636681,
            "range": "± 26945052",
            "unit": "ns/iter"
          },
          {
            "name": "image_loader/png_224_f32_nchw/w4_buffers8",
            "value": 204511796,
            "range": "± 1236334",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w1_items1",
            "value": 15241451,
            "range": "± 325281",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w1_items2",
            "value": 7814883,
            "range": "± 159722",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w1_items4",
            "value": 4026204,
            "range": "± 88480",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w2_items2",
            "value": 3986220,
            "range": "± 176654",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w4_items1",
            "value": 7684241,
            "range": "± 54073",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/0",
            "value": 43104773,
            "range": "± 97983",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/1",
            "value": 43350397,
            "range": "± 206042",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/2",
            "value": 21782832,
            "range": "± 33601",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/4",
            "value": 11282227,
            "range": "± 513961",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/sequential",
            "value": 14960516,
            "range": "± 3914",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/1",
            "value": 5657396,
            "range": "± 15404",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/2",
            "value": 5657815,
            "range": "± 134142",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/4",
            "value": 5654106,
            "range": "± 17236",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/8",
            "value": 5655139,
            "range": "± 11665",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/0",
            "value": 34130943,
            "range": "± 349183",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/1",
            "value": 36080136,
            "range": "± 256384",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/2",
            "value": 18230650,
            "range": "± 287982",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/4",
            "value": 12984215,
            "range": "± 79178",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/4",
            "value": 264731934,
            "range": "± 254971",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/16",
            "value": 78698627,
            "range": "± 3726702",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/64",
            "value": 20868095,
            "range": "± 373512",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/1000",
            "value": 2473,
            "range": "± 18",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/1000",
            "value": 4200,
            "range": "± 89",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/10000",
            "value": 21127,
            "range": "± 104",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/10000",
            "value": 37963,
            "range": "± 264",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/100000",
            "value": 234090,
            "range": "± 1912",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/100000",
            "value": 394310,
            "range": "± 8042",
            "unit": "ns/iter"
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
        "date": 1794303052968,
        "tool": "cargo",
        "benches": [
          {
            "name": "async_http/futures/w1_c64",
            "value": 110897624,
            "range": "± 1466335",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w1_c64",
            "value": 113397236,
            "range": "± 1493605",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/futures/w2_c32",
            "value": 106709769,
            "range": "± 1804377",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w2_c32",
            "value": 110796259,
            "range": "± 6027234",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/futures/w4_c16",
            "value": 103042742,
            "range": "± 1355430",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w4_c16",
            "value": 124270526,
            "range": "± 17028654",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/futures/w8_c1",
            "value": 734409379,
            "range": "± 5311864",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w8_c1",
            "value": 733042853,
            "range": "± 4595397",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1",
            "value": 161535,
            "range": "± 3182",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/8",
            "value": 46028,
            "range": "± 243",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/32",
            "value": 23382,
            "range": "± 100",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/128",
            "value": 11718,
            "range": "± 48",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/512",
            "value": 7119,
            "range": "± 48",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1024",
            "value": 6054,
            "range": "± 369",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/4096",
            "value": 4860,
            "range": "± 42",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1",
            "value": 1211324,
            "range": "± 91942",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/8",
            "value": 140120,
            "range": "± 3056",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/32",
            "value": 44452,
            "range": "± 1520",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/128",
            "value": 26556,
            "range": "± 1094",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/512",
            "value": 20114,
            "range": "± 573",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1024",
            "value": 22045,
            "range": "± 571",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/4096",
            "value": 14266,
            "range": "± 384",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items1",
            "value": 4993491,
            "range": "± 20314",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w1_items1",
            "value": 5020125,
            "range": "± 19086",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items2",
            "value": 2562803,
            "range": "± 4932",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items4",
            "value": 1317953,
            "range": "± 32423",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w1_items4",
            "value": 1367931,
            "range": "± 68596",
            "unit": "ns/iter"
          },
          {
            "name": "image_item/decode_pad_float_normalize",
            "value": 662483,
            "range": "± 3347",
            "unit": "ns/iter"
          },
          {
            "name": "image_item/decode",
            "value": 431595,
            "range": "± 1217",
            "unit": "ns/iter"
          },
          {
            "name": "image_collate/f32_64x3x224x224/NCHW_buffers0",
            "value": 20894853,
            "range": "± 891535",
            "unit": "ns/iter"
          },
          {
            "name": "image_collate/f32_64x3x224x224/NCHW_buffers4",
            "value": 3535106,
            "range": "± 135702",
            "unit": "ns/iter"
          },
          {
            "name": "image_collate/f32_64x3x224x224/NHWC_buffers0",
            "value": 25068862,
            "range": "± 182255",
            "unit": "ns/iter"
          },
          {
            "name": "image_loader/png_224_f32_nchw/w1_buffers0",
            "value": 365112514,
            "range": "± 1054729",
            "unit": "ns/iter"
          },
          {
            "name": "image_loader/png_224_f32_nchw/w1_buffers8",
            "value": 243444706,
            "range": "± 3490807",
            "unit": "ns/iter"
          },
          {
            "name": "image_loader/png_224_f32_nchw/w4_buffers0",
            "value": 254859929,
            "range": "± 3488810",
            "unit": "ns/iter"
          },
          {
            "name": "image_loader/png_224_f32_nchw/w4_buffers8",
            "value": 206980212,
            "range": "± 1997354",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w1_items1",
            "value": 20025350,
            "range": "± 33855",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w1_items2",
            "value": 10086896,
            "range": "± 8986",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w1_items4",
            "value": 5234790,
            "range": "± 183215",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w2_items2",
            "value": 5310648,
            "range": "± 329506",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w4_items1",
            "value": 10071723,
            "range": "± 13377",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/0",
            "value": 35043352,
            "range": "± 20899",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/1",
            "value": 35154268,
            "range": "± 153661",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/2",
            "value": 17621625,
            "range": "± 50164",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/4",
            "value": 9143463,
            "range": "± 323820",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/sequential",
            "value": 14958616,
            "range": "± 29298",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/1",
            "value": 5655819,
            "range": "± 9189",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/2",
            "value": 5655527,
            "range": "± 34395",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/4",
            "value": 5652389,
            "range": "± 20866",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/8",
            "value": 5653097,
            "range": "± 3461",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/0",
            "value": 42726157,
            "range": "± 89658",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/1",
            "value": 44627080,
            "range": "± 424580",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/2",
            "value": 22851915,
            "range": "± 386695",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/4",
            "value": 15832286,
            "range": "± 79322",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/4",
            "value": 264631199,
            "range": "± 98337",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/16",
            "value": 80880155,
            "range": "± 2899742",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/64",
            "value": 20221862,
            "range": "± 500294",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/1000",
            "value": 2628,
            "range": "± 34",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/1000",
            "value": 4248,
            "range": "± 26",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/10000",
            "value": 21619,
            "range": "± 950",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/10000",
            "value": 40385,
            "range": "± 338",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/100000",
            "value": 220664,
            "range": "± 2199",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/100000",
            "value": 395871,
            "range": "± 7144",
            "unit": "ns/iter"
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
        "date": 1797966818940,
        "tool": "cargo",
        "benches": [
          {
            "name": "async_http/futures/w1_c64",
            "value": 105852618,
            "range": "± 699551",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w1_c64",
            "value": 104621417,
            "range": "± 482642",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/futures/w2_c32",
            "value": 100138894,
            "range": "± 1023263",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w2_c32",
            "value": 105338636,
            "range": "± 16459316",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/futures/w4_c16",
            "value": 98162788,
            "range": "± 623238",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w4_c16",
            "value": 131492638,
            "range": "± 15843796",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/futures/w8_c1",
            "value": 731441815,
            "range": "± 3866936",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w8_c1",
            "value": 736150556,
            "range": "± 1899537",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1",
            "value": 126758,
            "range": "± 2305",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/8",
            "value": 38074,
            "range": "± 1404",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/32",
            "value": 18487,
            "range": "± 1024",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/128",
            "value": 9657,
            "range": "± 196",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/512",
            "value": 5924,
            "range": "± 101",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1024",
            "value": 5048,
            "range": "± 41",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/4096",
            "value": 4161,
            "range": "± 28",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1",
            "value": 1194003,
            "range": "± 77492",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/8",
            "value": 132694,
            "range": "± 5595",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/32",
            "value": 42571,
            "range": "± 1256",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/128",
            "value": 24029,
            "range": "± 939",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/512",
            "value": 18854,
            "range": "± 437",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1024",
            "value": 21052,
            "range": "± 371",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/4096",
            "value": 17186,
            "range": "± 956",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items1",
            "value": 4377952,
            "range": "± 11002",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w1_items1",
            "value": 4403105,
            "range": "± 5375",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items2",
            "value": 2227187,
            "range": "± 4173",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items4",
            "value": 1139203,
            "range": "± 62318",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w1_items4",
            "value": 1150946,
            "range": "± 41406",
            "unit": "ns/iter"
          },
          {
            "name": "image_item/decode_pad_float_normalize",
            "value": 495747,
            "range": "± 47110",
            "unit": "ns/iter"
          },
          {
            "name": "image_item/decode",
            "value": 312179,
            "range": "± 761",
            "unit": "ns/iter"
          },
          {
            "name": "image_collate/f32_64x3x224x224/NCHW_buffers0",
            "value": 11376801,
            "range": "± 288289",
            "unit": "ns/iter"
          },
          {
            "name": "image_collate/f32_64x3x224x224/NCHW_buffers4",
            "value": 2599388,
            "range": "± 3228",
            "unit": "ns/iter"
          },
          {
            "name": "image_collate/f32_64x3x224x224/NHWC_buffers0",
            "value": 13179663,
            "range": "± 1273012",
            "unit": "ns/iter"
          },
          {
            "name": "image_loader/png_224_f32_nchw/w1_buffers0",
            "value": 262113492,
            "range": "± 1819314",
            "unit": "ns/iter"
          },
          {
            "name": "image_loader/png_224_f32_nchw/w1_buffers8",
            "value": 168365880,
            "range": "± 2254483",
            "unit": "ns/iter"
          },
          {
            "name": "image_loader/png_224_f32_nchw/w4_buffers0",
            "value": 182107651,
            "range": "± 1362916",
            "unit": "ns/iter"
          },
          {
            "name": "image_loader/png_224_f32_nchw/w4_buffers8",
            "value": 148758109,
            "range": "± 1011755",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w1_items1",
            "value": 14645170,
            "range": "± 242119",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w1_items2",
            "value": 7456014,
            "range": "± 129721",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w1_items4",
            "value": 3918528,
            "range": "± 117468",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w2_items2",
            "value": 3894476,
            "range": "± 152881",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w4_items1",
            "value": 7363393,
            "range": "± 610346",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/0",
            "value": 39939571,
            "range": "± 31793",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/1",
            "value": 40128244,
            "range": "± 248779",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/2",
            "value": 20115555,
            "range": "± 37578",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/4",
            "value": 10599821,
            "range": "± 387815",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/sequential",
            "value": 16174878,
            "range": "± 39941",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/1",
            "value": 6203152,
            "range": "± 106056",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/2",
            "value": 6203641,
            "range": "± 128236",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/4",
            "value": 6159364,
            "range": "± 122344",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/8",
            "value": 6139238,
            "range": "± 123916",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/0",
            "value": 31763439,
            "range": "± 47483",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/1",
            "value": 33874924,
            "range": "± 355889",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/2",
            "value": 18848115,
            "range": "± 256961",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/4",
            "value": 19161824,
            "range": "± 1068589",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/4",
            "value": 266545746,
            "range": "± 206209",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/16",
            "value": 74730315,
            "range": "± 2214896",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/64",
            "value": 20797853,
            "range": "± 495530",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/1000",
            "value": 2539,
            "range": "± 16",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/1000",
            "value": 4204,
            "range": "± 51",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/10000",
            "value": 25110,
            "range": "± 150",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/10000",
            "value": 45547,
            "range": "± 162",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/100000",
            "value": 271127,
            "range": "± 2742",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/100000",
            "value": 480088,
            "range": "± 7915",
            "unit": "ns/iter"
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
        "date": 1798016445079,
        "tool": "cargo",
        "benches": [
          {
            "name": "async_http/futures/w1_c64",
            "value": 110197195,
            "range": "± 1067034",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w1_c64",
            "value": 109989928,
            "range": "± 874839",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/futures/w2_c32",
            "value": 104316516,
            "range": "± 2229683",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w2_c32",
            "value": 109251853,
            "range": "± 11276265",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/futures/w4_c16",
            "value": 102335785,
            "range": "± 620150",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w4_c16",
            "value": 122634337,
            "range": "± 14919790",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/futures/w8_c1",
            "value": 733547000,
            "range": "± 2755075",
            "unit": "ns/iter"
          },
          {
            "name": "async_http/threads/w8_c1",
            "value": 735763062,
            "range": "± 3747830",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1",
            "value": 126504,
            "range": "± 1899",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/8",
            "value": 35243,
            "range": "± 724",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/32",
            "value": 17523,
            "range": "± 221",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/128",
            "value": 9007,
            "range": "± 251",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/512",
            "value": 5942,
            "range": "± 89",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/1024",
            "value": 5384,
            "range": "± 33",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/sequential/bs/4096",
            "value": 4241,
            "range": "± 11",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1",
            "value": 1191092,
            "range": "± 89733",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/8",
            "value": 129522,
            "range": "± 3297",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/32",
            "value": 41490,
            "range": "± 1235",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/128",
            "value": 23106,
            "range": "± 1387",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/512",
            "value": 18581,
            "range": "± 396",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/1024",
            "value": 20632,
            "range": "± 890",
            "unit": "ns/iter"
          },
          {
            "name": "batch_size/parallel/bs/4096",
            "value": 16407,
            "range": "± 1109",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items1",
            "value": 4992397,
            "range": "± 18043",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w1_items1",
            "value": 5018810,
            "range": "± 14129",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items2",
            "value": 2558003,
            "range": "± 17726",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w0_items4",
            "value": 1311538,
            "range": "± 32214",
            "unit": "ns/iter"
          },
          {
            "name": "first_batch/w1_items4",
            "value": 1366014,
            "range": "± 74969",
            "unit": "ns/iter"
          },
          {
            "name": "image_item/decode_pad_float_normalize",
            "value": 425312,
            "range": "± 32150",
            "unit": "ns/iter"
          },
          {
            "name": "image_item/decode",
            "value": 283675,
            "range": "± 17871",
            "unit": "ns/iter"
          },
          {
            "name": "image_collate/f32_64x3x224x224/NCHW_buffers0",
            "value": 14593380,
            "range": "± 1114296",
            "unit": "ns/iter"
          },
          {
            "name": "image_collate/f32_64x3x224x224/NCHW_buffers4",
            "value": 1419833,
            "range": "± 83593",
            "unit": "ns/iter"
          },
          {
            "name": "image_collate/f32_64x3x224x224/NHWC_buffers0",
            "value": 18016588,
            "range": "± 346655",
            "unit": "ns/iter"
          },
          {
            "name": "image_loader/png_224_f32_nchw/w1_buffers0",
            "value": 233989227,
            "range": "± 2950322",
            "unit": "ns/iter"
          },
          {
            "name": "image_loader/png_224_f32_nchw/w1_buffers8",
            "value": 154700040,
            "range": "± 4336286",
            "unit": "ns/iter"
          },
          {
            "name": "image_loader/png_224_f32_nchw/w4_buffers0",
            "value": 167587879,
            "range": "± 2399130",
            "unit": "ns/iter"
          },
          {
            "name": "image_loader/png_224_f32_nchw/w4_buffers8",
            "value": 130797195,
            "range": "± 2727992",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w1_items1",
            "value": 20033131,
            "range": "± 26756",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w1_items2",
            "value": 10103010,
            "range": "± 11946",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w1_items4",
            "value": 5269946,
            "range": "± 209563",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w2_items2",
            "value": 5265552,
            "range": "± 347914",
            "unit": "ns/iter"
          },
          {
            "name": "item_concurrency/w4_items1",
            "value": 10103345,
            "range": "± 30688",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/0",
            "value": 39934073,
            "range": "± 21989",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/1",
            "value": 40077718,
            "range": "± 88734",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/2",
            "value": 20125702,
            "range": "± 134651",
            "unit": "ns/iter"
          },
          {
            "name": "num_workers/workers/4",
            "value": 10451557,
            "range": "± 357967",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/sequential",
            "value": 13129491,
            "range": "± 388152",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/1",
            "value": 5008947,
            "range": "± 100368",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/2",
            "value": 5015270,
            "range": "± 79663",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/4",
            "value": 4999310,
            "range": "± 56203",
            "unit": "ns/iter"
          },
          {
            "name": "prefetch_depth/depth/8",
            "value": 5034718,
            "range": "± 60087",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/0",
            "value": 26442871,
            "range": "± 394482",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/1",
            "value": 27229477,
            "range": "± 1072840",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/2",
            "value": 14878379,
            "range": "± 453617",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/local_files/num_workers/4",
            "value": 9868278,
            "range": "± 459746",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/4",
            "value": 263871606,
            "range": "± 99430",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/16",
            "value": 81325700,
            "range": "± 4194311",
            "unit": "ns/iter"
          },
          {
            "name": "real_world/remote_2ms/threads/64",
            "value": 20992709,
            "range": "± 402695",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/1000",
            "value": 2630,
            "range": "± 10",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/1000",
            "value": 4313,
            "range": "± 75",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/10000",
            "value": 21143,
            "range": "± 182",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/10000",
            "value": 40420,
            "range": "± 1357",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/sequential/100000",
            "value": 226079,
            "range": "± 5370",
            "unit": "ns/iter"
          },
          {
            "name": "sampler/random/100000",
            "value": 403850,
            "range": "± 3349",
            "unit": "ns/iter"
          }
        ]
      }
    ]
  }
}