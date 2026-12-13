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

% The title page has a black background. All body links and syntax use print colours.
\definecolor{GNNInk}{HTML}{131313}
\definecolor{GNNAccent}{HTML}{AE1414}
\AtBeginDocument{%
  \hypersetup{urlcolor=GNNAccent,citecolor=GNNAccent,linkcolor=GNNAccent,filecolor=GNNAccent}%
}
\AddToHook{env/titlepage/begin}{%
  \pagecolor{black}\color{white}%
  \renewcommand{\Huge}{\fontsize{22}{26}\selectfont}%
  \hypersetup{urlcolor=white}%
}
\AddToHook{env/titlepage/after}{\nopagecolor}
% Keep code readable without relying on the syntax highlighter's hue choices.
\newcommand{\GNNcode}[1]{\textcolor{GNNInk}{#1}}
\newcommand{\GNNkey}[1]{\textcolor{GNNAccent}{\textbf{#1}}}
\makeatletter
\@for\GNNtoken:=Alert,Annotation,Attribute,BaseN,BuiltIn,Char,Comment,CommentVar,Constant,ControlFlow,DataType,DecVal,Documentation,Error,Float,Function,Import,Information,Keyword,Operator,Other,Preprocessor,SpecialChar,SpecialString,String,Variable,VerbatimString,Warning\do{%
  \expandafter\let\csname\GNNtoken Tok\endcsname\GNNcode}
\let\KeywordTok\GNNkey
\let\ControlFlowTok\GNNkey
\makeatother
\newcommand{\GNNplate}[7]{%
  \thispagestyle{empty}%
  \noindent\begin{minipage}[t][0.97\textheight][s]{\linewidth}
  \setlength{\parindent}{0pt}\setlength{\parskip}{0pt}%
  \color{GNNInk}\raggedright
  {\sffamily\bfseries\fontsize{10}{12}\selectfont\color{GNNAccent}%
    GNN\quad / \quad GRAPHICAL ABSTRACT\hfill #1\par}%
  \vspace{5pt}{\color{GNNAccent}\rule{\linewidth}{0.8pt}\par}%
  \vspace{14pt}%
  {\sffamily\bfseries\fontsize{24}{28}\selectfont #2\par}%
  \vspace{7pt}%
  {\fontsize{13}{17}\selectfont #3\par}%
  \vfill
  #4\par
  \vfill
  {\centering\fontsize{15}{20}\selectfont\color{GNNAccent}$\displaystyle #5$\par}%
  \vspace{12pt}%
  {\fontsize{12}{16}\selectfont #6\par}%
  \vfill
  {\color{GNNAccent}\rule{\linewidth}{0.5pt}\par}%
  \vspace{6pt}%
  {\sffamily\fontsize{10}{13}\selectfont\textbf{\color{GNNAccent}#7}\hfill
    State-space models\quad / \quad\thepage\par}%
  \end{minipage}\par\clearpage}
\newcommand{\GNNatlas}{%
  \setcounter{page}{2}%
  \GNNplate{I\quad / \quad REPRESENTATION}
    {What does a column mean?}
    {Both models map hidden states to readings. In a finite sensor the entries
     are probabilities. In the oscillator they are coefficients of a linear map.}
    {\includegraphics[width=\linewidth,alt={The last column of A contains two probabilities summing to one. The last column of H adds bias to both sensors with different gains.}]{../figures/gnn_atlas_matrices.png}}
    {A_{ij}=p(o=i\mid s=j)\qquad \mathbb{E}[y\mid x]=Hx}
    {Choose state 1 on the left. Reading 1 is four times as likely as reading 0.
     On the right, hold position and velocity fixed. A unit increase in bias moves
     the first sensor twice as far as the second. Normalising the columns of \(H\)
     would change the instrument.}
    {Next\quad Condition on a discrete observation}
  \GNNplate{II\quad / \quad CATEGORICAL INFERENCE}
    {How does a reading change belief?}
    {Begin with two equally likely states. A reading selects a row of the sensor
     matrix. Multiply each entry by its prior weight to find the joint masses.}
    {\includegraphics[width=\linewidth,alt={A first reading of zero favours state zero. A first reading of one favours state one more strongly. Full bars show the posterior after division by the evidence.}]{../figures/gnn_atlas_conditioning.png}}
    {p(s=j\mid o=i)=\frac{A_{ij}D_j}{\sum_k A_{ik}D_k}}
    {The two pairs of bars show alternative outcomes of one measurement.
     Dividing by the evidence restores unit mass and preserves the odds. The
     sensor is asymmetric, so exchanging the outcome labels alone cannot turn
     one posterior into the other.}
    {Next\quad Condition on a continuous observation}
  \GNNplate{III\quad / \quad GAUSSIAN INFERENCE}
    {Is it position or sensor bias?}
    {Suppose the oscillator returns \(y=(1,-0.5)^\top\) at the first sample.
     The first sensor reads position plus bias. The second reads velocity
     plus half the bias. Each reading also contains noise.}
    {\includegraphics[width=\linewidth,alt={The dashed prior ellipse is broad. After conditioning, position and bias trade off along a narrow descending ellipse. Dots mark the two means.}]{../figures/gnn_atlas_landscape.png}}
    {m^+=m+PH^\top(HPH^\top+R)^{-1}(y-Hm)}
    {Dots mark the means. Each ellipse is one unit of Mahalanobis distance
     from its mean in the position--bias marginal. The tilt shows why a
     larger position can explain the same reading as a smaller bias. The
     update uses the full prior covariance \(P\) and sensor covariance \(R\).}
    {Next\quad Test the role of dynamics}
  \GNNplate{IV\quad / \quad OBSERVABILITY}
    {What can time reveal?}
    {Shift position, velocity and bias by \(d=(-1,-0.5,1)^\top\).
     Both expected readings stay fixed at the first sample. The transition
     \(F\) then moves the physical state and the bias at different rates.}
    {\includegraphics[width=\linewidth,alt={Both differences start at zero. After one transition the first sensor difference becomes negative and the second positive. Curves show differences in means over the declared horizon.}]{../figures/gnn_atlas_information.png}}
    {\Delta\mathbb{E}[y_t]=HF^{t-1}d\qquad Hd=0,\quad HFd\ne 0}
    {The hidden direction spans the null space of \(H\). Stacking \(H\)
     above \(HF\) therefore gives full column rank. This separates initial
     states in the noiseless model. With noise, the curves describe expected
     differences and uncertainty remains.}
    {Derivations\quad See the source supplement}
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
  \fontsize{8.5}{10.1}\selectfont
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
  pdfsubject={From latent dynamics and observation laws to inference and action},
  pdfkeywords={GNN, active inference, generative models, model notation, state-space models, Bayesian filtering}}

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
