# Wind turbine generator failure

Marks the wind turbine generators that need an inspection, from 40 sensor readings per turbine. A small neural network does the scoring, behind an HTTP API and a demo page.

This began as coursework in the Post Graduate Program in AI and Machine Learning (Great Learning, University of Texas at Austin). I rebuilt the notebook as a package with tests, an API and a container.

## Results

On 5,000 test rows that played no part in training or in choosing the model:

| | Failed | Healthy |
|---|---|---|
| Marked for inspection | 246 | 11 |
| Not marked | 36 | 4,707 |

It caught 87% of the failures, and 96% of the rows it marked were real failures.

Accuracy would look better and say less: only about 6% of the rows are failures, so a model that never raises an alarm would score 94%.

## How it works

1. **Prepare.** Gaps are filled with the training median and each sensor is scaled. Both are fitted on training rows only.
2. **Train.** Four networks are compared: plain, with dropout, with batch normalisation, and with class weights.
3. **Choose.** The network and its alarm threshold are picked on held-back validation rows by F2, which counts a missed failure more than a false alarm. A broken generator costs more than an inspection.
4. **Test once.** The chosen model is scored on the test file. All numbers are in `reports/metrics.json`.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[demo,test]"
pytest
streamlit run app.py            # demo page
uvicorn turbine.api:app         # API, with docs at /docs
```

To train again, add the two files described in `data/README.md`, then run `python -m turbine.train`.

## Deploy it

- **API:** `docker build -t wind-turbine-failure . && docker run -p 8000:8000 wind-turbine-failure`. The image runs on any container host.
- **Demo page:** on Streamlit Community Cloud, choose this repository and `app.py`.

## Limits

- The sensor names are disguised, so the model can't say which part is failing.
- The data has no dates. It shows which readings look like a failure, not how long before one.
- The four networks score close to each other on validation, so the choice between them could change with another split.
- It is a worked example, not a maintenance tool.
