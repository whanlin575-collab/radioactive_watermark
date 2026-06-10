#!/usr/bin/env python3
"""
Pre-resolve \ref{} and \eqref{} into actual numbers for pandoc DOCX export.
Reads thesis_combined.tex, walks structure to assign numbers, writes
thesis_combined_docx.tex with all \ref/\eqref replaced.
"""
import re
import sys

INPUT = "thesis_combined.tex"
OUTPUT = "thesis_combined_docx.tex"


def main():
    with open(INPUT) as f:
        src = f.read()

    # Build label -> number mapping by walking the source from top to bottom.
    # Counters
    chap_n = 0
    sec_n = 0
    fig_n = 0
    tab_n = 0
    eq_n = 0
    # Theorem-like environments are numbered per-chapter via [chapter] in newtheorem.
    thm_per_chap = {}  # chap_n -> running counter (theorem/lemma/cor share counter)
    def_per_chap = {}
    rem_per_chap = {}
    ass_per_chap = {}

    label_map = {}

    # We'll scan line by line, but for environments we need to look at the
    # \begin{xxx}...\label{...}...\end{xxx} pattern. Easiest: scan tokens.

    # Track current open environment to attribute \label correctly.
    # Use a simple state machine that scans the file char by char isn't
    # necessary — we can use a regex that captures labels with their context.

    pos = 0
    chap_n = 0
    cur_thm_chap = 0  # chapter for theorem counters
    sub_n = 0  # subsection counter within section
    sub_chap = 0
    alg_n = 0
    app_chap = 0  # appendix chapter number (A, B, C...)

    # Strategy: pass over the source, look for \chapter, \section, \begin{env}, \label{}, \end{env}.
    # Use a lightweight stack of open environments to know what \label belongs to.

    env_stack = []
    eq_envs = {"equation", "align", "gather", "multline", "eqnarray", "equation*", "align*"}
    fig_envs = {"figure", "figure*"}
    tab_envs = {"table", "table*", "longtable"}
    thm_envs = {"theorem", "lemma", "proposition", "corollary"}
    def_envs = {"definition"}
    rem_envs = {"remark"}
    ass_envs = {"assumption"}
    alg_envs = {"algorithm"}
    in_appendix = False

    # Tokenize
    tokens = re.finditer(
        r"\\chapter(\*?)(?:\[[^\]]*\])?\{[^}]*\}"
        r"|\\appendix\b"
        r"|\\section(\*?)(?:\[[^\]]*\])?\{[^}]*\}"
        r"|\\subsection(\*?)(?:\[[^\]]*\])?\{[^}]*\}"
        r"|\\begin\{([A-Za-z*]+)\}"
        r"|\\end\{([A-Za-z*]+)\}"
        r"|\\label\{([^}]+)\}",
        src,
    )
    for m in tokens:
        s = m.group(0)
        if s.startswith("\\appendix"):
            in_appendix = True
            chap_n = 0
            app_chap = 0
            continue
        if s.startswith("\\chapter"):
            star = m.group(1)
            if star == "*":
                continue  # 不编号章
            if in_appendix:
                app_chap += 1
                cur_thm_chap = app_chap
            else:
                chap_n += 1
                cur_thm_chap = chap_n
            sec_n = 0
            sub_n = 0
            continue
        if s.startswith("\\section"):
            star = m.group(2)
            if star == "*":
                continue
            sec_n += 1
            sub_n = 0
            continue
        if s.startswith("\\subsection"):
            star = m.group(3)
            if star == "*":
                continue
            sub_n += 1
            continue
        if s.startswith("\\begin"):
            env = m.group(4)
            env_stack.append(env)
            if env in eq_envs:
                eq_n += 1
                # record current eq number; \label inside this env will map to eq_n
            elif env in fig_envs:
                fig_n += 1
            elif env in tab_envs:
                tab_n += 1
            elif env in thm_envs:
                thm_per_chap[cur_thm_chap] = thm_per_chap.get(cur_thm_chap, 0) + 1
            elif env in def_envs:
                def_per_chap[cur_thm_chap] = def_per_chap.get(cur_thm_chap, 0) + 1
            elif env in rem_envs:
                rem_per_chap[cur_thm_chap] = rem_per_chap.get(cur_thm_chap, 0) + 1
            elif env in ass_envs:
                ass_per_chap[cur_thm_chap] = ass_per_chap.get(cur_thm_chap, 0) + 1
            elif env in alg_envs:
                alg_n += 1
            continue
        if s.startswith("\\end"):
            env = m.group(5)
            if env_stack and env_stack[-1] == env:
                env_stack.pop()
            continue
        if s.startswith("\\label"):
            lab = m.group(6)
            # Determine context
            cur_env = env_stack[-1] if env_stack else None
            if cur_env in eq_envs:
                label_map[lab] = ("eq", str(eq_n))
            elif cur_env in fig_envs:
                label_map[lab] = ("fig", str(fig_n))
            elif cur_env in tab_envs:
                label_map[lab] = ("tab", str(tab_n))
            elif cur_env in thm_envs:
                label_map[lab] = ("thm", f"{cur_thm_chap}.{thm_per_chap[cur_thm_chap]}")
            elif cur_env in def_envs:
                label_map[lab] = ("def", f"{cur_thm_chap}.{def_per_chap[cur_thm_chap]}")
            elif cur_env in rem_envs:
                label_map[lab] = ("rem", f"{cur_thm_chap}.{rem_per_chap[cur_thm_chap]}")
            elif cur_env in ass_envs:
                label_map[lab] = ("ass", f"{cur_thm_chap}.{ass_per_chap[cur_thm_chap]}")
            elif cur_env in alg_envs:
                label_map[lab] = ("alg", str(alg_n))
            else:
                # No env: chapter / section / subsection label
                if lab.startswith("chap:") or lab.startswith("app:"):
                    if in_appendix:
                        label_map[lab] = ("chap", "附录" + chr(ord('A') + app_chap - 1))
                    else:
                        label_map[lab] = ("chap", str(chap_n))
                elif lab.startswith("sec:"):
                    label_map[lab] = ("sec", f"{cur_thm_chap}.{sec_n}")
                elif lab.startswith("subsec:"):
                    label_map[lab] = ("subsec", f"{cur_thm_chap}.{sec_n}.{sub_n}")
                else:
                    label_map[lab] = ("?", lab)

    # Print resolved labels
    print(f"resolved {len(label_map)} labels")
    unresolved = [l for l, (t, _) in label_map.items() if t == "?"]
    if unresolved:
        print("  unresolved:", unresolved[:10])

    # Now substitute \ref and \eqref
    def repl_ref(m):
        lab = m.group(1)
        if lab in label_map:
            t, n = label_map[lab]
            return n
        return m.group(0)  # keep original

    def repl_eqref(m):
        lab = m.group(1)
        if lab in label_map:
            t, n = label_map[lab]
            return f"({n})"
        return m.group(0)

    new = re.sub(r"\\ref\{([^}]+)\}", repl_ref, src)
    new = re.sub(r"\\eqref\{([^}]+)\}", repl_eqref, new)

    # Also strip \label{} entries since pandoc DOCX won't use them and they
    # otherwise appear in the body sometimes.
    new = re.sub(r"\\label\{[^}]+\}", "", new)

    with open(OUTPUT, "w") as f:
        f.write(new)
    print(f"wrote {OUTPUT} ({len(new)} chars)")


if __name__ == "__main__":
    main()
