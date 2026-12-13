# LaTeX Preamble

This file contains project-local LaTeX additions consumed by the template renderer.
Keep it minimal until the manuscript needs additional math, table, or figure support.

Every package below ships with a base TeX Live installation. Anything outside that
set must be loaded through the `\IfFileExists` guard the template itself uses for
`seqsplit` (see `output/pdf/_combined_manuscript.tex`), so a missing package
degrades instead of failing the build:

```
\IfFileExists{pkg.sty}{\usepackage{pkg}}{<fallback definition>}
```

`cleveref` was loaded here unguarded until 2026-09-05. It resolved only from a
hand-installed personal `texmf` tree (`kpsewhich cleveref.sty` →
`~/Library/texmf/...`, an eight-year-old copy that triggered LaTeX's "First Aid"
patch), it is absent from the `texlive-basic` scheme, and the document contains
zero `\cref`/`\Cref` calls — every cross-reference goes through pandoc-crossref,
which emits plain `\ref`. Reinstating it means guarding it AND converting the
`\ref` calls.

```latex
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{hyperref}
\usepackage{natbib}

% The template owns the title, author, DOI and page geometry. Apply colours
% only inside its title page. Place fixed (non-floating) visual abstracts
% before the contents so the first numbered text section remains the Abstract.
\definecolor{GNNMidnight}{HTML}{0C2039}
\definecolor{GNNInk}{HTML}{102841}
\definecolor{GNNSea}{HTML}{007269}
\definecolor{GNNRust}{HTML}{BF4625}
\definecolor{GNNSky}{HTML}{AEEBF0}
\AddToHook{env/titlepage/begin}{%
  \pagecolor{GNNMidnight}\color{white}%
  \renewcommand{\Huge}{\fontsize{21}{25}\selectfont}%
  \hypersetup{urlcolor=GNNSky}%
}
\AddToHook{env/titlepage/after}{\nopagecolor}
\newcommand{\GNNplate}[7]{%
  \thispagestyle{empty}%
  \noindent\begin{minipage}[t][0.97\textheight][s]{\linewidth}
  \setlength{\parindent}{0pt}\setlength{\parskip}{0pt}%
  \color{GNNInk}\raggedright
  {\sffamily\bfseries\fontsize{10}{12}\selectfont\color{GNNSea}%
    GNN\quad / \quad GRAPHICAL ABSTRACT\hfill #1\par}%
  \vspace{5pt}{\color{GNNSea}\rule{\linewidth}{0.8pt}\par}%
  \vspace{14pt}%
  {\sffamily\bfseries\fontsize{24}{28}\selectfont #2\par}%
  \vspace{7pt}%
  {\fontsize{13}{17}\selectfont #3\par}%
  \vfill
  #4\par
  \vfill
  {\centering\fontsize{15}{20}\selectfont\color{GNNSea}$\displaystyle #5$\par}%
  \vspace{12pt}%
  {\fontsize{12}{16}\selectfont #6\par}%
  \vfill
  {\color{GNNSea}\rule{\linewidth}{0.5pt}\par}%
  \vspace{6pt}%
  {\sffamily\fontsize{10}{13}\selectfont\textbf{\color{GNNRust}#7}\hfill
    Static perception\quad / \quad\thepage\par}%
  \end{minipage}\par\clearpage}
\newcommand{\GNNatlas}{%
  \setcounter{page}{2}%
  \GNNplate{I\quad / \quad MODEL}
    {Read down each column}
    {In a GNN specification, the order of tensor indices carries meaning.
    The same state can predict a sensor reading or a future state.}
    {\includegraphics[width=\linewidth,alt={Likelihood columns favour matching observations. The two action slices favour staying and switching respectively.}]{../figures/gnn_atlas_matrices.png}}
    {A_{os}=p(o\mid s)\qquad B_{s'su}=p(s'\mid s,u)}
    {Fix a state \(s\). Its column in \(A\) distributes probability over observations
    \(o\). Fixing an action \(u\) selects a slice of \(B\), whose columns distribute
    probability over next states \(s'\). Each column sums to one.}
    {Next\quad Condition on a reading}
  \GNNplate{II\quad / \quad INFERENCE}
    {What did the sensor reveal?}
    {Start with equal prior weights \(D_s\). A reading selects a row of \(A\).
    Multiplying that row by the prior gives the joint masses shown below.}
    {\includegraphics[width=\linewidth,alt={The first observation favours state zero. The second favours state one more strongly.}]{../figures/gnn_atlas_conditioning.png}}
    {p(s\mid o)=\frac{A_{os}D_s}{p(o)}\qquad p(o)=\sum_j A_{oj}D_j}
    {Divide each joint mass by the total for its reading. This keeps the ratio
    between the two states and restores unit mass. The sensor's asymmetry makes
    the two posterior distributions differ even after swapping state labels.}
    {Next\quad Recover the update by minimisation}
  \GNNplate{III\quad / \quad VARIATIONAL FREE ENERGY}
    {Where free energy is lowest}
    {Keep the first reading fixed. Every point on this curve represents a
    candidate belief \(q=(x,1-x)\) about the same hidden state.}
    {\includegraphics[width=\linewidth,alt={A convex free energy curve touches the surprise line at the posterior. The shaded gap is relative entropy.}]{../figures/gnn_atlas_landscape.png}}
    {F(q,o)=-\log p(o)+D_{\mathrm{KL}}\!\left(q\,\Vert\,p(s\mid o)\right)}
    {The shaded gap is the divergence from the trial belief to the exact
    posterior. It is nonnegative and vanishes only at that posterior. Here the
    trial family contains every binary belief, so it can reach the bound.}
    {Next\quad Average over possible readings}
  \GNNplate{IV\quad / \quad INFORMATION}
    {How much can a sensor teach?}
    {Now vary the prior while keeping the sensor fixed. At each prior, average
    the change in belief over both possible readings, weighted by their probabilities.}
    {\includegraphics[width=\linewidth,alt={The entropy curve bounds the expected gain. Their separation is conditional entropy. The marked values use a uniform prior.}]{../figures/gnn_atlas_information.png}}
    {I(S;O)=\sum_o p(o)\,D_{\mathrm{KL}}\!\left(p(s\mid o)\,\Vert\,D\right)}
    {The annotations use the uniform prior from the model. At either extreme the
    state is known, so there is nothing to learn. This calculation concerns a
    single reading before any action or policy selection.}
    {Methods\quad See the supplemental source surface}
  \thispagestyle{empty}}


% Contents listing: article.cls prefixes every \l@section entry with
% \addvspace{1.0em}, which across ten sections costs about ten lines and pushed
% the ~40-entry listing one line past page 2 — leaving a third sheet carrying a
% single "10 References" line. Tighten that inter-section gap for the duration
% of \tableofcontents only, inside a group, so body spacing is untouched and no
% entry is dropped (reducing \tocdepth would have hidden 29 real subsections).
\makeatletter
\let\GNNoriginaltableofcontents\tableofcontents
\renewcommand{\tableofcontents}{%
  \GNNatlas
  \begingroup
  \setlength{\parskip}{0pt}%
  \renewcommand{\addvspace}[1]{\vskip 2\p@}%
  \GNNoriginaltableofcontents
  \endgroup}
\makeatother
% Document metadata. config.yaml declares a subtitle and a keyword list, and
% the producer emits both as tokens, but the template's \hypersetup writes only
% pdftitle/pdfauthor/pdflang -- so `pdfinfo` reported no Subject and no
% Keywords. This block runs after the template's, so it wins.
%
% The two values below are WRITTEN by scripts/z_generate_manuscript_variables.py
% (sync_preamble_metadata), never typed. A double-brace token cannot be used here:
% preamble.md is substituted into output/manuscript/ like any other section, but
% the template's _manuscript_source.py then copies the raw file back over that
% copy, so an unresolved token would reach hyperref and land in the PDF's
% metadata verbatim.
\hypersetup{
  pdfsubject={A text language and modular processing pipeline for Active Inference generative models},
  pdfkeywords={GNN, active inference, generative models, model notation, pipeline automation}}

% Bounded identifier splitting. The template defines
%   \protected\def\breaktt#1{\begingroup\ttfamily\seqsplit{#1}\endgroup}
% and \seqsplit permits a break after EVERY character with no continuation cue.
% In the 2026-09-05 PDF that rendered `model_family_manifest.json` as
% `model_family_manifest.js` + `on` and the former variable script as
% `(src/manusc` + `ript_variables.py`. The first is itself a valid filename, so
% a reader cannot tell a line break from a name. Keep seqsplit's guarantee that
% no code token overflows the measure, but forbid breaks inside the last
% \GNNttTail characters (an extension is never orphaned) and inside the first
% \GNNttHead (a one- or two-letter fragment is never left behind).
\makeatletter
\newcount\GNN@ttlen
\newcount\GNN@ttpos
\newcount\GNN@ttleft
\def\GNNttHead{2}
\def\GNNttTail{5}
\def\GNN@ttstop{}
\long\def\GNN@ttcount#1{%
  \ifx#1\GNN@ttstop \let\GNN@ttnext\relax
  \else \advance\GNN@ttlen\@ne \let\GNN@ttnext\GNN@ttcount \fi
  \GNN@ttnext}
\long\def\GNN@ttemit#1{%
  \ifx#1\GNN@ttstop \let\GNN@ttnext\relax
  \else
    #1%
    \advance\GNN@ttpos\@ne
    \GNN@ttleft\GNN@ttlen \advance\GNN@ttleft-\GNN@ttpos
    \ifnum\GNN@ttpos>\GNNttHead
      \ifnum\GNN@ttleft>\GNNttTail \discretionary{}{}{}\fi
    \fi
    \let\GNN@ttnext\GNN@ttemit
  \fi
  \GNN@ttnext}
\protected\def\breaktt#1{%
  \begingroup
  \ttfamily
  \GNN@ttlen\z@ \GNN@ttcount#1\GNN@ttstop
  \GNN@ttpos\z@ \GNN@ttemit#1\GNN@ttstop
  \endgroup}
\makeatother

% Declarations the template's combined-PDF renderer requires
% (infrastructure/rendering/_pdf_combined_preamble.py). Absent here, it warns
% "Preamble is missing declarations required by manuscript content" and
% appends these exact lines itself; declaring them explicitly silences the
% warning without changing the typeset document.
\usepackage{listings}
\lstset{basicstyle=\ttfamily\small,breaklines=true,columns=fullflexible}
\newtheorem{theorem}{Theorem}[section]
\newtheorem{remark}[theorem]{Remark}
\newtheorem{example}[theorem]{Example}
```
