# Handover checklist — prepare now, push later

## Name


| Role                   | Suggested name                                   |
| ---------------------- | ------------------------------------------------ |
| Zip / folder           | `Medical-Concept Confidence Evaluation Pipeline` |
| GitHub repository slug | `Medical-Concept-Confidence-Evaluation-Pipeline` |
| README title           | Medical-Concept Confidence Evaluation Pipeline   |


## Before first push

The folder already has a clean, independent git history: a single
`Initial commit` on branch `main`, no remote configured, and no history from
`nhsengland/ASR_Core20Plus5`. Confirm with `git log --oneline --all` — it
should show exactly one commit. If it shows more than one, or shows commits
you don't recognise, stop and check with Ziyuan before pushing.

1. Create an **empty** repository under `nhsengland` — do not initialise it
   with a README, licence or `.gitignore` on GitHub, since this package
   already has them.
2. Unzip this package and open a terminal in the unzipped folder.
3. Run:

```bash
git remote add origin git@github.com:nhsengland/Medical-Concept-Confidence-Evaluation-Pipeline.git
git push -u origin main
```

If SSH is unavailable, use the HTTPS remote instead:

```bash
git remote add origin https://github.com/nhsengland/Medical-Concept-Confidence-Evaluation-Pipeline.git
git push -u origin main
```

## Licence and open-code checklist

- MIT `LICENSE` is in the package root — keep it unless NHS England policy requires a different licence.
- See `docs/Open_Code_Checklist.md` for the publishing checklist.





