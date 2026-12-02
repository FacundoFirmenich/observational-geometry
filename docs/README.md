# Epistemic atlas / Atlas epistémico

**Facundo Firmenich** · [ORCID](https://orcid.org/0009-0002-6578-3811)

## English

Open `index.html` directly in a modern browser after downloading or cloning the repository. This is a standalone HTML document: the bilingual data, SVG renderer, styles and interaction logic are embedded. No JavaScript packages, build server, MathBox, CDN, account, network or GitHub Actions are required. The links to local computation files and logs work when the full repository is present. GitHub's file viewer displays HTML as source; download the file or use a local browser to use the interactive interface.

The 42 nodes cover sections 1–15 of the current principal manuscript and the nine appendices. The 56 labelled relations distinguish proof ideas, geometric realisation, complementary acquisition, conceptual boundaries and computational evidence. The guided tour follows the manuscript's conceptual progression, including complete transport as a complementary contract. Each node has a scientific question, a result, a mathematical expression, a proof idea, explicit hypotheses and manuscript section/page locators in English and Spanish. The map, index, search, language, light/dark theme, zoom, selected-node focus, related-node navigation and direct URL fragments work locally. The acquisition explorer evaluates exact formulas and distinguishes minimum ray counts, screen lower bounds and sufficient robust local designs.

The 22 scientific tasks link to existing source code, actual execution logs and executable local commands. The atlas is a pedagogical interpretation of the results, not a substitute for their full proofs. The private PDFs and LaTeX source are excluded. No empirical measurements, Lean certificates or new scientific experiments are claimed by this interface.

Rebuild and run the atlas's standard-library tests from the root:

```sh
python docs/build_atlas.py
python -m unittest discover -s tests -p test_atlas.py -v
```

The optional browser audit (`python docs/check_browser.py runs/atlas_browser`) requires Playwright and a Chromium executable (`CHROMIUM_BIN` defaults to `/usr/bin/chromium`). The audit is optional and is not a dependency of any scientific replay. The recorded browser audit tested all 42 nodes in both languages in 1440×1000 and 390×844 viewports, plus the interactive controls, with network requests blocked. It loads the authored HTML directly into Chromium; it is not a claim that a public Pages deployment was tested.

## Castellano

Abrí `index.html` directamente en un navegador moderno después de descargar o clonar el repositorio. El documento HTML es autónomo: incorpora los datos bilingües, el renderizador SVG, los estilos y la lógica de interacción. No necesita paquetes JavaScript, servidor de compilación, MathBox, CDN, cuenta, conexión ni GitHub Actions. Los enlaces a archivos de cálculo y registros locales funcionan si está presente el repositorio completo. El visor de archivos de GitHub muestra el fuente HTML; descargá el archivo o abrilo en el navegador local para usar la interfaz interactiva.

Los 42 nodos abarcan las secciones 1–15 del manuscrito principal actual y sus nueve apéndices. Las 56 relaciones etiquetadas distinguen ideas demostrativas, realizaciones geométricas, adquisiciones complementarias, distinciones conceptuales y evidencia computacional. El recorrido guiado sigue la progresión conceptual del manuscrito, incluido el transporte completo como contrato complementario. Cada nodo incluye pregunta científica, resultado, expresión matemática, idea de la prueba, hipótesis explícitas y localizadores de sección y página en inglés y castellano. El mapa, índice, buscador, idioma, modo claro/oscuro, zoom, centrado, navegación entre conceptos relacionados y enlaces directos mediante fragmentos de URL funcionan localmente. El explorador de adquisición evalúa fórmulas exactas y distingue mínimos de rayos, cotas inferiores de pantallas y diseños locales resistentes suficientes.

Las 22 tareas científicas enlazan con código existente, registros efectivos de ejecución y comandos ejecutables locales. El atlas es una interpretación pedagógica de los resultados, no un sustituto de sus demostraciones completas. Se excluyen los PDF y fuentes LaTeX privados. La interfaz no afirma nuevas mediciones empíricas, certificados Lean ni nuevos experimentos científicos.

Desde la raíz, regenerá y ejecutá las pruebas del atlas con la biblioteca estándar:

```sh
python docs/build_atlas.py
python -m unittest discover -s tests -p test_atlas.py -v
```

La auditoría opcional del navegador (`python docs/check_browser.py runs/atlas_browser`) requiere Playwright y un ejecutable de Chromium (`CHROMIUM_BIN` tiene por defecto `/usr/bin/chromium`). Es opcional y no constituye dependencia de los cálculos científicos. La auditoría registrada comprobó los 42 nodos en ambos idiomas y tamaños 1440×1000 y 390×844, además de los controles interactivos, con las solicitudes de red bloqueadas. Carga directamente el HTML creado en Chromium; no afirma haber probado un sitio público desplegado con Pages.
