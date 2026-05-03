# GitHub upload steps for the paper

## Recommended repository

Use a clear repository name:

```text
mohammedzizi1/coral-rf
```

Recommended public link for the paper:

```text
https://github.com/mohammedzizi1/coral-rf
```

## Manual upload through GitHub website

1. Go to GitHub and create a new **public** repository named `coral-rf`.
2. Do not add a README, license, or `.gitignore` during creation.
3. Unzip `coral-rf-github-ready.zip`.
4. Upload the files/folders from `coral-rf-github-ready/`.
5. Commit the upload with this message:

```text
Initial release of CoRAL-RF research code
```

## Command-line upload

From the unzipped folder:

```bash
bash scripts/publish_to_github.sh https://github.com/mohammedzizi1/coral-rf.git
```

## Paper sentence

```text
The source code and reproducibility notebook for CoRAL-RF are available at: https://github.com/mohammedzizi1/coral-rf.
```

## After acceptance

Create a GitHub release named `v1.0.0` and archive the release with Zenodo or your institution's repository if the journal requires a DOI.
