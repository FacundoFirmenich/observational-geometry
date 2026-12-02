# Geometría observacional — suplemento computacional

**Facundo Firmenich** · [ORCID](https://orcid.org/0009-0002-6578-3811)

Ejecución autónoma local. No requiere GitHub Actions. Se excluyen el manuscrito privado, sus fuentes LaTeX, las pruebas escritas, los borradores editoriales y el material separado para futuros trabajos.

```sh
python -m pip install -r verification/requirements.txt
python -m unittest discover -s tests -v
python reproduce.py runs/replay_001
```

El lanzador comprueba la integridad de las entradas antes y después, ejecuta las 22 tareas y registra el código de salida de cada una. Los archivos `run.sh` y `run.bat` ejecutan las pruebas y la reproducción local. El directorio de salida tiene que ser nuevo. Para limitar el consumo de recursos, añadí `--jobs 1` al comando de reproducción. La tabla de tareas y sus alcances está en `README.md`.

La reproducción local de cierre y las pruebas se documentan en `release_evidence/`. Las identidades exactas y los cálculos numéricos están diferenciados; los teoremas generales se sostienen mediante las demostraciones del manuscrito. No se afirma certificación Lean. No se ha asignado una licencia pública sin decisión expresa del autor.
