# POL-03 Card testing and payment velocity

## Pattern
Criminals check stolen cards with many small payments in a few minutes, followed by a large one.

## Outcome
Count the payments made by the account in the hour before the flagged payment. Six or more means BLOCK. Three, four or five means HOLD. Two or fewer is normal.
