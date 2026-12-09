# Lab 10 - Handoff Instructions

Student: Saliha Zeynep Cire
Student ID: 74149

## Completed Local Work

- Fashion-MNIST model verification
- FastAPI deployment
- 16 successful automated Lab 10 tests
- Locust load testing
- Monitoring and drift detection
- Retraining policy and technical debt documentation
- Miras AI web application
- 9 successful Miras AI automated tests
- 5 successful manual demonstration predictions
- README files, report and screenshots
- GitHub Actions workflow configuration

## Windows Setup

Use Python 3.11 and PowerShell.

Open the lab10 directory.

    py -3.11 -m venv .venv

    .\.venv\Scripts\Activate.ps1

    python -m pip install --upgrade pip

    python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu

    python -m pip install -r requirements-local.txt

    python -m pip check

## Run Lab 10

    python -m uvicorn app:app --host 127.0.0.1 --port 8000

Browser:

    http://127.0.0.1:8000/docs

## Run Miras AI

Open another terminal, activate the same environment,
and enter the individual_project directory.

    python -m uvicorn heritage_api:app --host 127.0.0.1 --port 8001

Browser:

    http://127.0.0.1:8001/

## Automated Tests

From lab10:

    python -m pytest tests/ -v

From lab10/individual_project:

    python -m pytest tests/ -v

Expected local results: 16 and 9 successful tests.

## Experimental Dependencies

Fashion-MNIST data can be downloaded by the regression
test. The load and drift preparation scripts use the
existing Lab 8 dataset directory.

The Lab 9 comparison script uses the previous
Lab 9 latency summary.

Keep the existing Lab 8 and Lab 9 directories.

## Remaining Student Actions

1. Review and understand the implementation.
2. Install dependencies on Windows.
3. Repeat local tests and verify both applications.
4. Review screenshots before public sharing.
5. Add lab10 and the workflow to the existing repository.
6. Ensure both model checkpoints are tracked.
7. Push changes and verify successful GitHub Actions.
8. Demonstrate an intentional CI failure on a separate branch.
9. Do not merge the intentionally failing test into main.
10. Update documentation with actual CI results.
11. Submit the required repository link.

## Important

Remote CI results have not yet been verified.
Public hosting and automatic retraining are not implemented.
Review the assignment requirements and collaboration policy
before submission.

