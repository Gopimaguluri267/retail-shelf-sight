# Security and privacy

This software handles camera footage of real people. Please report problems privately rather than
in a public issue, using GitHub's **Report a vulnerability** button on this repository's Security
tab. Examples:

- footage or unblurred faces could leave the machine, or be seen without the review password
- the face blur misses faces in a way that could be fixed
- a way to read files outside the clips folder through the review app
- secrets (camera logins, API keys) could leak into logs, images or the repository

Please include steps to reproduce, but no footage of real people.

Running it safely:

- Keep the review app behind a private tunnel (e.g. Tailscale, Cloudflare Access); never open its
  port to the internet. Use a long, random `REVIEW_PASSWORD`.
- Keep `.env`, `configs/config.yaml`, zone files, `data/` and `models/` out of version control
  (all are gitignored here).
- Check the face blur on your own cameras before turning the hosted judge on, and follow your local
  laws on video surveillance and notices.
