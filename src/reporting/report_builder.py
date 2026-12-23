from __future__ import annotations

from typing import Any

from jinja2 import Template
from markupsafe import Markup, escape

from src.models.process_schema import ProcessModel

_HTML_TEMPLATE = Template("""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<title>Relatório de Simulação — {{ model.name }}</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; max-width: 980px; margin: 2rem auto; padding: 0 1rem; color: #1e293b; }
  h1, h2, h3 { color: #0f172a; }
  table { border-collapse: collapse; width: 100%; margin: 1rem 0; }
  th, td { border: 1px solid #cbd5e1; padding: 0.5rem 0.75rem; text-align: left; }
  th { background: #f1f5f9; }
  .badge-ok { background: #dcfce7; color: #166534; padding: 2px 8px; border-radius: 999px; font-size: 0.85rem; }
  .badge-warn { background: #fee2e2; color: #991b1b; padding: 2px 8px; border-radius: 999px; font-size: 0.85rem; }
  .card { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 1rem; margin: 1rem 0; }
</style>
</head>
<body>
  <h1>Relatório de Simulação de Filas: {{ model.name }}</h1>
  <p>{{ model.description }}</p>

  <h2>1. Fluxo do Processo</h2>
  <pre>{{ mermaid_diagram }}</pre>

  <h2>2. Observações dos Dados e Distribuições</h2>
  <ul>
    {% for src in model.sources %}
    <li><strong>Fonte {{ src.name }}</strong>: {{ src.interarrival_distribution.family }} ({{ src.interarrival_distribution.provenance.value }}) — amostra n={{ src.interarrival_distribution.sample_size or 'N/A' }}</li>
    {% endfor %}
    {% for st in model.stations %}
    <li><strong>Estação {{ st.name }}</strong> ({{ st.servers }} servidor(es)): {{ st.service_distribution.family }} ({{ st.service_distribution.provenance.value }}) — amostra n={{ st.service_distribution.sample_size or 'N/A' }}</li>
    {% endfor %}
  </ul>

  <h2>3. Premissas e Respostas HITL</h2>
  <ul>
    {% for a in model.assumptions %}
    <li><strong>{{ a.key }}</strong>: {{ a.value }} — <em>{{ a.description }}</em> ({{ a.provenance.value }})</li>
    {% endfor %}
  </ul>

  <h2>4. Resultados Simulados (Caso Base vs Cenários)</h2>
  <table>
    <thead>
      <tr>
        <th>Cenário</th>
        <th>Estável?</th>
        <th>Chegadas</th>
        <th>Saídas</th>
        <th>Espera Média ({{ model.simulation.base_unit.value }})</th>
        <th>Espera P95 ({{ model.simulation.base_unit.value }})</th>
        <th>Fila Média</th>
        <th>Utilização</th>
      </tr>
    </thead>
    <tbody>
      {% for row in rows %}
      <tr>
        <td>{{ row.name }}</td>
        <td><span class="{{ 'badge-ok' if row.stable else 'badge-warn' }}">{{ 'Estável' if row.stable else 'Instável (ρ ≥ 1)' }}</span></td>
        <td>{{ "%.1f"|format(row.arrivals) }}</td>
        <td>{{ "%.1f"|format(row.completed) }}</td>
        <td>{{ "%.2f"|format(row.avg_wait) }} ± {{ "%.2f"|format(row.avg_wait_ci) }}</td>
        <td>{{ "%.2f"|format(row.p95_wait) }}</td>
        <td>{{ "%.2f"|format(row.avg_queue) }}</td>
        <td>{{ "%.1f%%"|format(row.utilization * 100) }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>

  <h2>5. Análise Executiva e Recomendações</h2>
  <div class="card">{{ executive_summary_html }}</div>
</body>
</html>""", autoescape=True)


def build_mermaid_diagram(model: ProcessModel) -> str:
    lines = ["flowchart LR"]
    st_idx = {st.name: j for j, st in enumerate(model.stations)}
    for i, src in enumerate(model.sources):
        lines.append(f'    G{i}["EntityGenerator: {src.name}"] --> Q0')
    for j, st in enumerate(model.stations):
        lines.append(f'    Q{j}["Queue: {st.name}"] --> S{j}["Server ({st.servers}x): {st.name}"]')
        if st.renege_distribution is not None:
            lines.append(f'    Q{j} -. "Abandono" .-> Reneged{j}["Reneged ({st.name})"]')
        if st.routes:
            for r in st.routes:
                pct = f"{r.probability * 100:.0f}%"
                if r.target_station and r.target_station in st_idx:
                    tj = st_idx[r.target_station]
                    lines.append(f'    S{j} -- "{pct}" --> Q{tj}')
                else:
                    lines.append(f'    S{j} -- "{pct}" --> Sink["EntitySink"]')
        else:
            if j + 1 < len(model.stations):
                lines.append(f"    S{j} --> Q{j + 1}")
            else:
                lines.append(f'    S{j} --> Sink["EntitySink"]')
    return "\n".join(lines)


def build_reports(
    model: ProcessModel,
    sim_results: dict[str, Any],
    executive_summary: str,
) -> tuple[str, str]:
    """Gera relatórios em Markdown e HTML autocontido."""
    mermaid = build_mermaid_diagram(model)

    entries = [sim_results["base"], *sim_results.get("scenarios", {}).values()]
    rows = []
    for entry in entries:
        if entry.get("error"):
            continue
        s = entry["simulation"]["summary"]
        rows.append(
            {
                "name": entry["name"],
                "stable": entry["compiled"]["is_system_stable"],
                "arrivals": s["total_arrivals"]["mean"],
                "completed": s["total_completed"]["mean"],
                "avg_wait": s["avg_wait"]["mean"],
                "avg_wait_ci": s["avg_wait"]["ci95"],
                "p95_wait": s["p95_wait"]["mean"],
                "avg_queue": s["avg_queue_length"]["mean"],
                "utilization": s["utilization"]["mean"],
            }
        )

    md_lines = [
        f"# Relatório de Simulação: {model.name}",
        "",
        model.description,
        "",
        "## Fluxo do Processo",
        "```mermaid",
        mermaid,
        "```",
        "",
        "## Resultados Comparativos",
        f"| Cenário | Estável | Chegadas | Saídas | Espera Média ({model.simulation.base_unit.value}) | P95 Espera | Fila Média | Utilização |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['name']} | {'Sim' if r['stable'] else 'Não'} | {r['arrivals']:.1f} | {r['completed']:.1f} | "
            f"{r['avg_wait']:.2f} ± {r['avg_wait_ci']:.2f} | {r['p95_wait']:.2f} | {r['avg_queue']:.2f} | {r['utilization']*100:.1f}% |"
        )
    md_lines.extend(["", "## Análise Executiva e Recomendações", executive_summary])

    safe_summary_html = Markup("<br>").join(escape(executive_summary).splitlines())
    md_text = "\n".join(md_lines)
    html_text = _HTML_TEMPLATE.render(
        model=model,
        mermaid_diagram=mermaid,
        rows=rows,
        executive_summary_html=safe_summary_html,
    )
    return md_text, html_text
