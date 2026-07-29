# Handover checklist — prepare now, push later

## Name


| Role                   | Suggested name                                   |
| ---------------------- | ------------------------------------------------ |
| Zip / folder           | `Medical-Concept Confidence Evaluation Pipeline` |
| GitHub repository slug | `Medical-Concept-Confidence-Evaluation-Pipeline` |
| README title           | Medical-Concept Confidence Evaluation Pipeline   |


## Before first push 

1. Create an **empty** public or internal repository under `nhsengland.`README, licence or `.gitignore` on GitHub are already in this package.
2. Unzip this package and open a terminal in the unzipped folder.
3. Run:

```bash
git init
git add .
git status   # confirm docs/MC_Confidence_Pipeline_README.png is listed; .venv*, results/, local_archive/ are not
git commit -m "$(cat <<'EOF'
Initial open-code release of the Medical-Concept Confidence Evaluation Pipeline.

EOF
)"
git branch -M main
git remote add origin git@github.com:nhsengland/Medical-Concept-Confidence-Evaluation-Pipeline.git
git push -u origin main
```

If SSH is unavailable, use the HTTPS remote instead:

```bash
git remote add origin https://github.com/nhsengland/Medical-Concept-Confidence-Evaluation-Pipeline.git
```

## Licence and open-code checklist

- MIT `LICENSE` is in the package root — keep it unless NHS England policy requires a different licence.
- See `docs/Open_Code_Checklist.md` for the publishing checklist.





