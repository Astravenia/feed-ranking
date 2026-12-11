# Feed Ranking

Replay two feed ranking policies on the same candidates. Inspect which items move into the top ten, how often previously unseen items appear, and how much time each ranking pass takes.

## Run the comparison

Use Python 3.11 or 3.12. On macOS, the LightGBM wheel may need the OpenMP runtime (`brew install libomp`).

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python replay.py --seed 7 --requests 48 --k 10
python -m unittest -v
```

## What happens in a replay?

- Generate 24,000 training impressions across 240 warm items. Reserve 48 new items for evaluation. Their content features are available at request time.
- Train separate user and item topic embeddings against clicked impressions using in-batch negatives. Learn a LightGBM click model on a second set of impressions using retrieval similarity, content quality and historical exposure.
- For each request, retrieve 80 candidates and send exactly that pool to both policies. One orders items by smoothed historical click-through rate. The other orders them by predicted click probability.
- The simulator supplies expected click probabilities for evaluation. Expected NDCG compares each ranking with the best ordering **within that candidate pool**. Cold share counts top-k slots occupied by items with no training impressions. The p95 timer includes feature assembly, scoring and sorting for the ranker; it excludes retrieval, training and network I/O.

## Reference replay

Results from seed 7, 48 requests and a top ten, with LightGBM 4.7.0:

| Policy | Expected NDCG@10 | Cold share@10 | Local rank p95 |
| --- | ---: | ---: | ---: |
| Historical CTR | 0.5216 | 0.0% | 0.004 ms |
| Learned ranker | 0.9739 | 9.38% | 0.112 ms |

On the first request, item 257 makes the learned top ten. It is new, so its historical CTR is the same prior as every other unseen item. The learned model can use its topic match and quality feature. Inspect `first_request_top_ids` in the JSON output or change the seed to compare another feed.

These results characterize this simulator: relevance is driven by topic and quality, both available to the learned ranker. Production lift needs independent traffic and outcomes. Timing varies by hardware. This repository implements the replay from scratch and generates all inputs locally.

## About Astravenia

This project is maintained in the [Astravenia GitHub organization](https://github.com/Astravenia). Learn more about Astravenia's AI education and open collaboration at [astravenia.com](https://astravenia.com/).
