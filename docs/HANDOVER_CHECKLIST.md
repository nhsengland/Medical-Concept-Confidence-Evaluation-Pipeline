# Handover checklist

The folder already has a clean, independent git history: a single
`Initial commit` on branch `main`, no remote configured, and no history from
`nhsengland/ASR_Core20Plus5`. Confirm with `git log --oneline --all` — it
should show exactly one commit. 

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

- MIT `LICENSE` is in the package root 
- See `docs/Open_Code_Checklist.md` for the publishing checklist.

