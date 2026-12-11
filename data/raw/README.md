# Dataset snapshot: UBL Insurers policy wordings

Put the instructor-approved PDFs here (download from https://ublinsurers.com/media/policy-wordings):

| File | Policy |
|---|---|
| `Motor-Insurance-Policy-Wording.pdf` | Motor insurance |
| `Home-Insurance-Policy-Wording.pdf` | Home insurance |
| `Personal-Accident-Insurance-Policy-Wording.pdf` | Personal accident |
| `Domestic-Air-Travel-Policy-Wording.pdf` | Domestic air travel |
| `Policy-Wording-ScheduleEx.-Countries.pdf` | International air travel |

Keep the original file names: the policy type and document title are derived from them
(`services/ingestion/ingestion/common.py`). Home, Motor and Personal Accident are scans (20 pages, read with OCR); Domestic and International have a text layer.
Record the download date in `report/team.json` (`dataset_snapshot_date`) and the SHA-256 of each file:

```powershell
Get-FileHash data\raw\*.pdf -Algorithm SHA256
```

## Snapshot used for this submission

| File | Pages | Text source | SHA-256 |
|---|---|---|---|
| Domestic-Air-Travel-Policy-Wording.pdf | 19 | text layer (pages 18-19 Urdu) | `ae80d89e9b74db65e7a071025f62f9300f9fcad3274ed324b424840af0f52413` |
| Home-Insurance-Policy-Wording.pdf | 14 | OCR (page 1 red print, colour-channel OCR) | `8d2a051fcdd9761e7e63652d6b16740b026e6217d477a2b9cc94dfac2b6375f3` |
| Motor-Insurance-Policy-Wording.pdf | 3 | OCR | `3b9719692ad6295ce6b69f67fcb2b63057975bb354e5508c28015323e751f660` |
| Personal-Accident-Insurance-Policy-Wording.pdf | 3 | OCR | `3f9e8ee930dad928b48894b258f801da8a1fd67f9fdee281f2749f1b0d77d54d` |
| Policy-Wording-ScheduleEx.-Countries.pdf | 23 | text layer | `cdc020b0c31acdd9fee680f6cd986eac1fb958dc4a6dcedf0549f0f70a7a0880` |

At 512 tokens with 10% overlap the parser produces about 131 chunks (48 international, 30 home, 28 domestic,
16 motor, 9 personal accident; exact counts depend on the tokenizer).
