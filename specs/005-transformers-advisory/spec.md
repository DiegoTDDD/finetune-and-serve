# Spec: 005-transformers-advisory

## Problem
The weekly security audit fails because transformers 5.23.0 has a published advisory fixed in a newer release.

## Requirements
- Move transformers from 5.23.0 to 5.27.1 in requirements.txt.
- No other pin changes.

## Acceptance
- The audit script passes and the test suite stays green.
