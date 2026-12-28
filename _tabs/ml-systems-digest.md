---
title: ML Systems Digest
icon: fas fa-newspaper
order: 0
---

A weekly summary of new arXiv papers on making large models faster and cheaper to train and serve: inference, training, quantization, kernels, architectures and RL systems. Each issue has a TL;DR, five must-reads, notable papers by area, and trends to watch.

> These digests are AI-assisted. Papers are found and summarized with Claude, mostly from their abstracts.
{: .prompt-info }

This page also lists the [Agentic GPU Serving](#agentic-gpu-serving) series.

{% assign digests = site.categories['Weekly Digest'] | sort: 'date' | reverse %}
{% assign current_month = '' %}
{% for post in digests %}
{% assign month = post.date | date: '%B %Y' %}
{% if month != current_month %}
## {{ month }}
{% assign current_month = month %}
{% endif %}
### [Week ending {{ post.date | date: '%b %-d' }}]({{ post.url | relative_url }})

{{ post.description }}

<details markdown="1">
<summary>Top 5 papers</summary>

{% for paper in post.top_papers %}
1. [{{ paper.title }}]({{ paper.url }})
{%- endfor %}

</details>
{% endfor %}

## Agentic GPU Serving

A companion series on AI agents that write GPU kernels and tune LLM serving engines.

{% assign scouts = site.categories['Agentic GPU Serving'] | sort: 'date' | reverse %}
{% for post in scouts %}
### [Agentic GPU Serving: week ending {{ post.date | date: '%b %-d' }}]({{ post.url | relative_url }})

{{ post.description }}

<details markdown="1">
<summary>Top picks</summary>

{% for paper in post.top_papers %}
1. [{{ paper.title }}]({{ paper.url }})
{%- endfor %}

</details>
{% endfor %}

## Older papers

[ML System Papers and Resources]({% post_url 2025-06-07-ml_systems %}) lists papers from December 2024 to June 2026.
