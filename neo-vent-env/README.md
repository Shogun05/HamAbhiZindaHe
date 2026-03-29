# NeoVentEnv

NeoVentEnv is a production-grade OpenEnv reinforcement learning environment for
neonatal mechanical ventilation. The agent acts as a respiratory therapist and
adjusts ventilator settings to keep SpO2 in range while minimising lung injury.

## Project layout

- env/: core environment, physics simulator, patient loader
- tasks/: task metadata for easy/medium/hard scenarios
- graders/: episode grading logic
- baseline/: LLM baseline runner
- data/: synthetic patient data (replace with real BPD-Neo data when available)
- tests/: smoke tests

## Quick start

1) Create a virtual environment and install requirements
   - pip install -r requirements.txt

2) Run a smoke test
   - pytest -q

3) Run the baseline (requires OpenAI API key)
   - OPENAI_API_KEY=sk-... python baseline/run_baseline.py

4) Use the OpenEnv adapter in a training loop
   - from env import OpenEnvAdapter
   - env = OpenEnvAdapter()
   - obs = env.reset("task_easy")
   - obs, reward, done, info = env.step({"delta_fio2": -0.02})

## Notes

- This environment uses a single-compartment lung model calibrated to patient
  morphology and clinical metadata.
- The synthetic dataset is a placeholder for BPD-Neo. Replace data/patients.csv
  with real data when available.
