# bruno-mello.com

Personal ML project showcase and technical blog built with **Astro**, **MDX**, **KaTeX** (LaTeX math), and **Shiki** syntax highlighting, deployed automatically to **GitHub Pages** with **Amazon Route 53** DNS.

## Local Development

```bash
npm install
npm run dev      # http://localhost:4321
npm run build    # production build -> dist/
npm run preview  # preview production build locally
```

## Adding Content

### New Blog Post
Create a `.md` or `.mdx` file in `src/content/blog/`:

```markdown
---
title: "My Post Title"
description: "One-line summary shown in the blog list and social cards."
pubDate: 2026-12-12
tags: ["ml", "pytorch"]
draft: false
---

Write standard Markdown, fenced code blocks, inline math like $y = Wx + b$,
or block math with `$$ ... $$`.
```

### New ML Project
Create a `.md` or `.mdx` file in `src/content/projects/`:

```markdown
---
title: "Project Name"
summary: "Short summary shown on the project card."
date: 2026-12-12
status: "in-progress" # learning | in-progress | completed
tags: ["pytorch", "vision"]
repoUrl: "https://github.com/bruno-mello-seattle/your-repo"
demoUrl: "https://..."
highlight: "Val accuracy: 94.2% on CIFAR-10"
featured: true
---
```

Push to `main` and GitHub Actions will automatically build and deploy the updated site.

## Route 53 DNS Setup (GitHub Pages)

In the **AWS Route 53 Console → Hosted zones → `bruno-mello.com`**, create these records:

| Record name | Type | Value |
| --- | --- | --- |
| *(blank / apex `bruno-mello.com`)* | `A` | `185.199.108.153`<br>`185.199.109.153`<br>`185.199.110.153`<br>`185.199.111.153` |
| `www` | `CNAME` | `bruno-mello-seattle.github.io` |

Once DNS propagates (usually a few minutes), GitHub Pages will provision an HTTPS certificate automatically (`Settings → Pages → Enforce HTTPS`).
