# Dark_Pattern (Asian heart)

This repository contains code for detecting and analyzing dark patterns (NLP + Vision). Large datasets and model weights are excluded from the repository and should be stored externally or tracked with Git LFS.

Included (what to commit)
- All source code: `app.py`, `Vision_/`, `NLP_/` (scripts, training and prediction code)
- `requirements.txt` and `web_requirements.txt`
- `templates/` and `static/` (web UI files)
- Notebooks for demonstration and experiments

Excluded (what NOT to commit)
- Virtual environment: `dp_env/`, `venv/`, `.venv/`
- Datasets: `NLP_Dataset/`, `Vision_Dataset/`
- Training outputs and model artifacts: `model_out/`, `outputs/`, `runs/`, `*.pt`, `*.safetensors`

Push instructions (example)

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/baby-rex/Dark_Pattern.git
git push -u origin main
```

If you have large model files you want to keep in the repo, use Git LFS:

```bash
brew install git-lfs   # macOS
git lfs install
git lfs track "*.pt"
git lfs track "*.safetensors"
git add .gitattributes
git add .
git commit -m "Track large model files with Git LFS"
git push origin main
```

Notes
- Before pushing, verify `.gitignore` excludes the large folders listed above.
- If you accidentally committed large files, use `git rm --cached <file>` and consider `bfg` or `git filter-repo` to remove them from history.
