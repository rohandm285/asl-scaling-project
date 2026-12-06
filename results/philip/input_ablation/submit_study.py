"""Submit three pilots and the remaining cases, with duplicate-submit protection."""

import argparse
import json
import os
from pathlib import Path
import subprocess


def save(path, receipt):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    temporary.replace(path)


def submit_array(command, repo, receipt_path, receipt, stage):
    receipt["pending_submission"] = stage
    save(receipt_path, receipt)
    try:
        response = subprocess.check_output(command, cwd=repo, text=True, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or "") + (error.output or "")
        if "Job cost estimated at" in detail and "Cannot proceed" in detail:
            receipt.pop("pending_submission")
            receipt["last_cost_rejection"] = {"stage": stage, "message": detail}
            save(receipt_path, receipt)
        raise SystemExit(f"Submission stopped:\n{detail or str(error)}") from None
    result = response.strip().split(";")[0]
    if not result.isdigit():
        raise SystemExit(f"Unexpected sbatch response; inspect the queue before retrying: {response}")
    receipt[f"{stage}_job"] = result
    receipt.pop("pending_submission")
    save(receipt_path, receipt)


def pilot_dependency(pilot_job, pilot_indices, repo):
    accounting = subprocess.check_output([
        "sacct", "--array", "--allocations", "--noheader", "--parsable2",
        "--jobs", pilot_job, "--format=JobID%40,State%30,ExitCode",
    ], cwd=repo, text=True)
    states = {}
    for line in accounting.splitlines():
        fields = [field.strip() for field in line.split("|")]
        if len(fields) >= 3:
            states[fields[0]] = (fields[1], fields[2])
    expected = [f"{pilot_job}_{index}" for index in pilot_indices]
    failed = {"FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "BOOT_FAIL", "DEADLINE", "PREEMPTED"}
    for job in expected:
        state, exit_code = states.get(job, ("", ""))
        if state.split(" ")[0] in failed or (state == "COMPLETED" and exit_code != "0:0"):
            raise SystemExit(f"Pilot {job} ended as {state} with exit {exit_code}. Inspect its log before submitting the remaining cases.")
    if all(states.get(job) == ("COMPLETED", "0:0") for job in expected):
        return []
    return [f"--dependency=afterok:{pilot_job}"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-rejected-remaining", metavar="PILOT_JOB_ID",
                        help="Recover the older launcher's pending marker after a confirmed remaining-array cost rejection")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    plan = json.loads((root / "source/study_plan.json").read_text())
    receipt_path = root / "submission.json"
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
    if receipt.get("remaining_job"):
        print("Existing submission retained:", json.dumps(receipt, indent=2))
        return
    lock = root / ".submission.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit("A submission lock exists. Inspect submission.json and the queue before retrying.")
    os.close(descriptor)
    try:
        receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
        if receipt.get("remaining_job"):
            print("Existing submission retained:", json.dumps(receipt, indent=2))
            return
        if args.resume_rejected_remaining:
            if receipt.get("pilot_job") != args.resume_rejected_remaining:
                raise SystemExit("The supplied pilot ID differs from submission.json. Inspect the receipt before proceeding.")
            if receipt.get("pending_submission") not in (None, "remaining"):
                raise SystemExit("The pending stage differs from the rejected remaining array. Inspect the receipt before proceeding.")
            receipt.pop("pending_submission", None)
            receipt["recovered_cost_rejection"] = {"stage": "remaining", "pilot_job": args.resume_rejected_remaining}
            save(receipt_path, receipt)
        if receipt.get("pending_submission"):
            raise SystemExit("A previous submission has an uncertain outcome. Inspect the queue and submission.json before retrying.")
        repo = Path(os.environ["SCRATCH"]) / "asl/repo"
        if not receipt.get("pilot_job"):
            indices = ",".join(str(index) for index in plan["pilot_indices"]) + "%1"
            submit_array(["sbatch", "--parsable", "--time=00:30:00", f"--array={indices}", str(root / "study.sbatch")],
                         repo, receipt_path, receipt, "pilot")
        remaining = [index for index in range(len(plan["cases"])) if index not in plan["pilot_indices"]]
        indices = ",".join(str(index) for index in remaining) + "%1"
        dependency = pilot_dependency(receipt["pilot_job"], plan["pilot_indices"], repo)
        submit_array(["sbatch", "--parsable", "--time=00:30:00", f"--array={indices}", *dependency, str(root / "study.sbatch")],
                     repo, receipt_path, receipt, "remaining")
        print(json.dumps(receipt, indent=2))
        print("Three pilot tasks, then 57 dependent tasks. One full GPU node at a time.")
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
