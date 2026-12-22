# SV-WAM Project Page

Static academic website for **SV-WAM: An Efficient Surround-View World-Action
Model for End-to-End Autonomous Driving**.

- Website: https://jinyangwang427.github.io/SV-WAM/
- Code and inference guide: https://github.com/JinyangWang427/SV-WAM
- Trajectory checkpoint: https://huggingface.co/jinyang11111/swam-nav-v4-best
- Paper: https://arxiv.org/abs/2609.03602

## Contents

`index.html` is the standalone project page. `images/` contains the figures,
posters and demonstrations used by the page, including 18 displayed videos.
`.nojekyll` enables ordinary static file serving.

## Preview

From the repository root:

```bash
python3 -m http.server 8000 --directory docs
```

Open http://localhost:8000/ in a browser.

## Publish

GitHub Pages uses **Deploy from a branch**, branch **main**, folder **/docs**.
Push website changes to `main` to update the existing project URL. Keep relative
media URLs relative to `docs/index.html`, since `/docs` becomes the website root.
No separate website branch or custom Actions workflow is needed.

Keep the Code, Weights and Inference Guide links synchronized with the root
README. Repository visibility controls access to the linked code and weights.
