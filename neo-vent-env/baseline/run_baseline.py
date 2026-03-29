"""
Baseline: runs GPT-4o against all 3 tasks and prints scores.
Usage:  OPENAI_API_KEY=sk-... python baseline/run_baseline.py
"""
import os
import json
from openai import OpenAI
from env.neovent_env import NeoVentEnv
from env.models import Action
from graders.grader import TaskGrader

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
env = NeoVentEnv()
grader = TaskGrader()

SYSTEM_PROMPT = """
You are an expert neonatal respiratory therapist managing mechanical ventilation
for a premature baby in the NICU. At each step you receive the baby's current
vitals and ventilator settings. You must decide small adjustments to keep the
baby stable while minimising lung damage.

Rules:
- Target SpO2: 91-95%. Below 88 is dangerous. Above 97 wastes oxygen.
- Target pCO2: 45-55 mmHg.
- Target Vt: 4-6 mL/kg body weight.
- Make SMALL changes. Never jump settings drastically.
- Wean FiO2 aggressively when SpO2 is in target.
- PEEP protects against lung collapse. Do not drop it below 4 without reason.

Respond ONLY with valid JSON matching this schema:
{
  "delta_pip":  <one of -2,-1,0,1,2>,
  "delta_peep": <one of -1,-0.5,0,0.5,1>,
  "delta_fio2": <one of -0.05,-0.02,0,0.02,0.05>,
  "delta_rr":   <one of -4,-2,0,2,4>,
  "reasoning":  "<brief clinical reasoning>"
}
"""


def run_task(task_id: str) -> float:
    obs = env.reset(task_id)
    history = []
    done = False

    while not done:
        user_msg = f"""
Patient: {obs.patient.gestational_age_weeks}wk gestation,
         {obs.patient.birth_weight_grams}g, BPD={obs.patient.bpd_grade}
Vitals:  SpO2={obs.vitals.spo2}%, pCO2={obs.vitals.pco2}mmHg,
         HR={obs.vitals.hr}bpm, Vt={obs.vitals.vt_ml}mL
Settings: PIP={obs.current_settings.pip}, PEEP={obs.current_settings.peep},
          FiO2={obs.current_settings.fio2}, RR={obs.current_settings.rr}
Alarms:  {obs.alarm_flags}
Step:    {obs.step_number}
Barotrauma index: {obs.cumulative_barotrauma_index:.3f}
"""
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.1,
            max_tokens=200,
        )

        raw = response.choices[0].message.content
        try:
            action_dict = json.loads(raw)
            action = Action(**action_dict)
        except Exception:
            action = Action()  # No-op if parse fails

        history.append(
            {
                "vitals": obs.vitals,
                "settings": obs.current_settings,
                "initial_compliance": env.simulator.state.compliance
                if len(history) == 0
                else history[0].get("initial_compliance"),
            }
        )

        obs, reward, done, info = env.step(action)
        print(
            f"  Step {info['step']:3d} | SpO2={obs.vitals.spo2:5.1f}% "
            f"| FiO2={obs.current_settings.fio2:.2f} "
            f"| Reward={reward.total:+.2f}"
        )

    score = grader.grade(env, history)
    return score


if __name__ == "__main__":
    results = {}
    for task in ["task_easy", "task_medium", "task_hard"]:
        print(f"\n{'='*50}")
        print(f"Running {task}...")
        score = run_task(task)
        results[task] = score
        print(f"Score: {score:.3f}")

    print(f"\n{'='*50}")
    print("BASELINE RESULTS")
    for k, v in results.items():
        print(f"  {k}: {v:.3f}")
    print(f"  Average: {sum(results.values())/3:.3f}")
