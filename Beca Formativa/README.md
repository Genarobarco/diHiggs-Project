# Informe Final — Beca Formativa 2025

## Contenido

```
main.tex          documento principal (autocontenido, clase article)
referencias.bib   bibliografía (BibTeX)
figs/             23 figuras extraídas de las diapositivas 'TauTrigger Meeting'
README.md         este archivo
```

El PDF compilado son 29 páginas.

## Subir a Overleaf

1. En Overleaf: **New Project → Upload Project** y arrastrar el `.zip` completo
   (sin descomprimir). Overleaf conserva la carpeta `figs/`, que es lo que
   espera el `\graphicspath{{figs/}}` del preámbulo.
2. Verificar que el documento principal sea `main.tex` (Menu → Main document).
3. Compilador: **pdfLaTeX**. Es el default; no hace falta cambiarlo.

La bibliografía es BibTeX clásico (`\bibliographystyle` + `\bibliography`), que
Overleaf resuelve solo. Si las citas aparecen como `[?]`, alcanza con recompilar
una segunda vez.

## Compilación local

```bash
latexmk -pdf main.tex        # o: pdflatex → bibtex → pdflatex ×2
```

**Silabación.** El documento carga `babel` con los patrones del español
(opciones `es-tabla`, para que las tablas se rotulen "Tabla" y no "Cuadro", y
`es-noshorthands`, que desactiva los atajos activos de babel-spanish). En
Overleaf y en una TeX Live completa los patrones ya vienen incluidos; en una
instalación Debian/Ubuntu mínima hay que agregar:

```bash
sudo apt-get install texlive-lang-spanish
```

Si los patrones no están, el preámbulo detecta la ausencia (`\IfFileExists`),
fija los rótulos a mano y compila igual, **pero la silabación será la inglesa y
cortará mal las palabras**. `lmodern`, `tocloft` y `microtype` se cargan con la
misma protección. Los términos técnicos en inglés (trigger, tracking, cluster,
mistag…) están declarados en un bloque `\hyphenation` del preámbulo para que no
se los parta con reglas españolas; si aparece alguno mal cortado, se agrega a
esa lista.

## Estructura visual

- Cada sección empieza en página nueva (`\clearpage` antes de cada `\section`).
  Esto reduce la carga visual y da margen al algoritmo de flotantes para ubicar
  figuras y tablas cerca del texto que las cita.
- Jerarquía de títulos: la sección lleva un rótulo gris pequeño (`SECCIÓN N`),
  el título en cuerpo `\LARGE` azul y un filete horizontal debajo; la subsección
  es `\large`, sin filete. Se ajusta en el bloque *Jerarquía de títulos* del
  preámbulo.
- Índice de una página después del resumen, con subsecciones en cuerpo menor.

## Campos a editar antes de entregar

Al inicio de `main.tex`, bajo *Macros de datos administrativos*:

| Macro | Valor actual (verificar) |
|---|---|
| `\Becario` | Genaro Barco |
| `\Director` | Dr. Fernando Monticelli |
| `\Codirector` | Dr. Hernán Wahlberg |
| `\LugarTrabajo` | IFLP, CONICET–UNLP |
| `\Institucion` | Facultad de Ciencias Exactas, UNLP |
| `\Periodo` | 1/3/2025 – 31/12/2025 |
| `\NroReporte` | IFLP–BF–2025/01 |

Los nombres de director y co-director se infirieron de la autoría de las
diapositivas (Barco, Monticelli, Beaucamp, Wahlberg); conviene confirmar el rol
formal de cada uno y, si corresponde, agregar a Jean Yves Beaucamp como
colaborador. Las fechas del período son tentativas.

## Sobre el template "estilo CERN"

El cuerpo del documento no depende del preámbulo: si más adelante se adopta una
clase oficial (`cern.cls` de los CERN Yellow Reports, o la plantilla de notas
PUB de ATLAS), basta reemplazar el bloque `PREÁMBULO` y la portada, conservando
las secciones tal como están.

## Figuras

Las figuras provienen de las diapositivas y están rotuladas
**ATLAS Simulation Internal**: material preliminar, de circulación interna a la
Colaboración, no aprobado para difusión pública. La portada incluye una nota al
respecto. Conviene consultar al director antes de distribuir el informe fuera
del ámbito de evaluación de la beca.
