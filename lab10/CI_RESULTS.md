# Continuous Integration Results

Student: Saliha Zeynep Cire
Student ID: 74149
Date: 9 December 2026

## Successful CI Run

- Workflow: Lab 10 ML Systems CI #1
- Branch: main
- Commit: 722779a
- Status: Success
- Duration: 1 minute 17 seconds

## Intentional Failure Run

- Workflow: Lab 10 ML Systems CI #2
- Branch: lab10-ci-failure
- Commit: a15d237
- Status: Expected failure
- Duration: 50 seconds
- Passed tests: 16
- Failed tests: 1
- Exit code: 1
- Reason: Intentional assertion failure

The intentionally failing test was isolated on a
separate branch and was not merged into main.

## Windows Verification

- Python: 3.11.8
- Lab 10 tests: 16/16 passed
- Miras AI tests: 9/9 passed
- Total: 25/25 passed
- Regression accuracy: 92.90%
- Minimum required accuracy: 90.30%
- Both model artifacts verified successfully.
- Both local web services started successfully.

## Evidence

https://github.com/salihazeynepcire-74149/ml-systems-labs/actions

## Conclusion

The CI pipeline successfully validates the working
implementation and detects intentionally failing tests.
The main branch remains functional.
