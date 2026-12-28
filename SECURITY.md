# Security Policy

Do not load untrusted PyTorch pickle checkpoints. Use safetensors whenever possible; the native checkpoint loader is safe by default and requires an explicit trusted conversion path for legacy files.

Keep the serving API on its loopback default. If binding to a public interface, set a strong API key and place the service behind an authenticated reverse proxy with request, queue, and rate limits.

Report suspected vulnerabilities privately to the project maintainers. Include the affected version, reproduction steps, and impact; do not include real credentials, private datasets, or model weights in the report.
