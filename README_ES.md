# Geometría observacional — suplemento computacional

**Facundo Firmenich** · [ORCID](https://orcid.org/0009-0002-6578-3811)

**[English](README.md)** · **[Atlas epistémico](docs/index.html)** · **[Instrucciones del atlas / atlas instructions](docs/README.md)**

## Atlas científico interactivo

Abrí `docs/index.html` en un navegador tras descargar el repositorio. El atlas bilingüe autónomo contiene 42 nodos científicos, 56 relaciones semánticas, un recorrido guiado, localizadores del manuscrito, los nueve apéndices, un explorador de adquisición basado en fórmulas exactas y enlaces a las 22 tareas científicas. Funciona sin conexión, sin MathBox, JavaScript externo ni automatización alojada. El visor de GitHub muestra el HTML como código; la vista interactiva se usa en el navegador local. El control opcional de navegador y su recibo están en `docs/`.

## Ejecución local

Ejecución autónoma local. No requiere GitHub Actions. Se excluyen el manuscrito privado, sus fuentes LaTeX, las pruebas escritas, los borradores editoriales y el material separado para futuros trabajos.

```sh
python -m pip install -r verification/requirements.txt
python -m unittest discover -s tests -v
python reproduce.py runs/replay_001
```

El lanzador comprueba la integridad de las entradas antes y después, ejecuta las 22 tareas y registra el código de salida de cada una. Los archivos `run.sh` y `run.bat` ejecutan las pruebas y la reproducción local. El directorio de salida tiene que ser nuevo. Para limitar el consumo de recursos, añadí `--jobs 1` al comando de reproducción. Usá Python 3.12 o 3.13 en un entorno virtual. El cálculo original registró Python 3.12.14; el suplemento depositado se reprodujo con Python 3.13.5 y las versiones fijadas en `verification/requirements.txt`. Podés listar las tareas con `python reproduce.py runs/unused --list` o seleccionar algunas con `python reproduce.py runs/seleccion_001 --only optical_spectrum local_geometry`. Para la ejecución completa, el directorio de salida debe estar dentro del repositorio por el requisito del lanzador histórico de cierre.

La reproducción local de cierre y las pruebas se documentan en `release_evidence/`. Las identidades exactas y los cálculos numéricos están diferenciados; los teoremas generales se sostienen mediante las demostraciones del manuscrito. No se afirma certificación Lean. No se ha asignado una licencia pública sin decisión expresa del autor.

## Cobertura científica

| Tarea | Cálculo reproducible |
| --- | --- |
| `finite_catalogue` | Inversa temporal finita exacta y rango de nueve rayos, órdenes 1–6. |
| `finite_stability` | Conversión exacta Stirling/Newton e identidades de Bianchi, órdenes 1–4. |
| `angular_norms` | Base y Gram exactos de nueve rayos; valores singulares numéricos con controles de alta precisión. |
| `optical_spectrum` | Espectros singulares al cuadrado y multiplicidades exactas, órdenes 0–3. |
| `local_revisions` | Identidades exactas FLRW, Jacobi, curvatura, espín y geometría local. |
| `cone_and_sampling` | Identidades de cono/Einstein y muestreo esférico/Jacobi. |
| `historical_identities` | Identidades simbólicas iniciales, geométrico-ópticas y adicionales. |
| `historical_certificates` | Etapas 17, 19, 20 y 21: rangos exactos, diseños y controles métricos analíticos. |
| `historical_transport` | Integraciones de transporte de bucles finitos y Brinkmann en las métricas analíticas declaradas. |
| `expansion` | Controles finitos de fórmula espectral general, núcleo y sector débil de casquetes. |
| `closure` | Adquisición agrupada, obstrucción cuadrática, norma de cuatro rayos, Bianchi, constitución, FLRW y construcciones normales independientes. |
| `temporal_lattice` | 18 casos racionales temporales y redondeos certificados de tasas. |
| `chebyshev` | Momentos/DCT exactos, inversión de coeficientes y testigos geométricos finitos. |
| `three_ray_module` | Verificación racional independiente del certificado de módulo de Gröbner. |
| `plane_wave` | Identidades exactas de onda plana suave de vacío. |
| `granular_optics` | Certificado primal/dual exacto de error local del operador de nueve rayos. |
| `local_geometry` | Euler–Bianchi, muestreo polinómico y testigos minimax exactos. |
| `robust_catalogue` | 91 certificados exactos de menores modulares del diseño resistente. |
| `robust_independent` | Comprobación independiente por eliminación de los 91 menores. |
| `conformal_parameter` | Identidades exactas de representante homogéneo y contraejemplo no conforme. |
| `independent_norms` | Identidades tensoriales y normas finitas independientes. |
| `independent_regressions` | Serie esférica y menor de rango completo exactos; cálculo numérico independiente de valores singulares. |

## Procedencia y alcance

Los insumos matemáticos son bases construidas exactamente, métricas analíticas y matrices de certificados, no observaciones empíricas. Las identidades exactas, la aritmética finita y las aproximaciones numéricas tienen alcances distintos. Los teoremas generales descansan en las demostraciones del manuscrito separado.

`SOURCE_PROVENANCE.json` identifica el archivo científico v7 por SHA-256, los originales copiados y las adaptaciones para omitir lecturas de fuentes privadas de pruebas. Esas adaptaciones afectan a procedencia o rutas, no a los cálculos matemáticos. La huella del informe histórico se conserva como registro previo, no como una comparación de bytes ejecutada aquí. `SHA256SUMS.txt` protege los archivos distribuidos. `release_evidence/replay.json` y los registros de tareas documentan la reproducción científica efectuada. Los recibos originales de `evidence/` se conservan como entradas cuando corresponde; no son nuevas ejecuciones. Los tests del atlas se suman a las pruebas científicas originales y no requieren paquetes externos.
