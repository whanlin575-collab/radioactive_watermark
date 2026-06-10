
Option Explicit

' ================================================================
'  LatexToWordOMath.bas
'  Purpose:
'    Convert the LaTeX subset used in thesis_combined.tex / 毕业论文终稿.docx
'    into Word native OMath objects without changing the Word document layout.
'
'  Usage:
'    1. Open the DOCX in Word.
'    2. Alt+F11 -> Insert -> Module.
'    3. Paste this whole file into the module.
'    4. Select the main body text (avoid the cover if desired).
'    5. Run ConvertLatexToWord_AllInSelection.
'
'  What it covers:
'    - Inline $...$ formulas.
'    - Display-equation paragraphs such as \zz_t = ...
'    - Most project macros: \vw, \bw, \zz, \xx, \EE, \DD, \loss.
'    - Common LaTeX commands: \frac, \sqrt, \sum, \Pr, \Phi, \mathcal,
'      \mathrm, \bm, \hat, \bar, \langle, \rangle, \leq, \geq, etc.
'
'  Important:
'    This is a thesis-specific converter, not a complete LaTeX compiler.
'    It maximizes coverage while preserving the existing DOCX formatting.
' ================================================================

Private Function RxReplace(ByVal s As String, ByVal pattern As String, ByVal repl As String) As String
    Dim rx As Object
    Set rx = CreateObject("VBScript.RegExp")
    rx.Global = True
    rx.IgnoreCase = False
    rx.Pattern = pattern
    RxReplace = rx.Replace(s, repl)
End Function

Private Function HasCJK(ByVal s As String) As Boolean
    Dim i As Long, code As Long
    For i = 1 To Len(s)
        code = AscW(Mid$(s, i, 1))
        If code >= &H4E00 And code <= &H9FFF Then
            HasCJK = True
            Exit Function
        End If
    Next i
    HasCJK = False
End Function

Private Function StripOneArg(ByVal s As String, ByVal cmd As String) As String
    Dim oldS As String
    Do
        oldS = s
        s = RxReplace(s, "\\" & cmd & "\{([^{}]*)\}", "$1")
    Loop While s <> oldS
    StripOneArg = s
End Function

Private Function ConvertNestedFracOnce(ByVal s As String) As String
    ' Repeated simple pass. Handles most thesis formulas but not arbitrary LaTeX recursion.
    s = RxReplace(s, "\\frac\{([^{}]*)\}\{([^{}]*)\}", "($1)/($2)")
    s = RxReplace(s, "\\tfrac\{([^{}]*)\}\{([^{}]*)\}", "($1)/($2)")
    s = RxReplace(s, "\\dfrac\{([^{}]*)\}\{([^{}]*)\}", "($1)/($2)")
    ConvertNestedFracOnce = s
End Function

Private Function ConvertFrac(ByVal s As String) As String
    Dim oldS As String
    Do
        oldS = s
        s = ConvertNestedFracOnce(s)
    Loop While s <> oldS
    ConvertFrac = s
End Function

Private Function ConvertSqrt(ByVal s As String) As String
    Dim oldS As String
    Do
        oldS = s
        s = RxReplace(s, "\\sqrt\{([^{}]*)\}", "√($1)")
    Loop While s <> oldS
    ConvertSqrt = s
End Function

Private Function ConvertSubSup(ByVal s As String) As String
    s = RxReplace(s, "_\{([^{}]*)\}", "_$1")
    s = RxReplace(s, "\^\{([^{}]*)\}", "^$1")
    ConvertSubSup = s
End Function

Private Function ConvertHatBar(ByVal s As String) As String
    ' Common hats/bars in this thesis.
    s = RxReplace(s, "\\hat\{([^{}]*)\}", "$1̂")
    s = RxReplace(s, "\\widehat\{([^{}]*)\}", "$1̂")
    s = Replace(s, "\hat", "")
    s = Replace(s, "\widehat", "")

    s = Replace(s, "\bar\alpha", "ᾱ")
    s = Replace(s, "\bar{s}", "s̄")
    s = Replace(s, "\bar s", "s̄")
    s = RxReplace(s, "\\bar\{([^{}]*)\}", "$1̄")
    s = Replace(s, "\bar", "")
    ConvertHatBar = s
End Function

Private Function LatexToLinear(ByVal s As String) As String
    s = Replace(s, vbCr, "")
    s = Replace(s, vbLf, "")
    s = Replace(s, Chr(11), "")

    ' Remove equation environments and alignment markers.
    s = Replace(s, "\begin{equation}", "")
    s = Replace(s, "\end{equation}", "")
    s = Replace(s, "\begin{align}", "")
    s = Replace(s, "\end{align}", "")
    s = Replace(s, "\begin{aligned}", "")
    s = Replace(s, "\end{aligned}", "")
    s = Replace(s, "\begin{split}", "")
    s = Replace(s, "\end{split}", "")
    s = Replace(s, "\begin{cases}", "")
    s = Replace(s, "\end{cases}", "")
    s = Replace(s, "&", " ")
    s = Replace(s, "\\", " ")

    ' Spacing and delimiters.
    s = Replace(s, "\left", "")
    s = Replace(s, "\right", "")
    s = Replace(s, "\bigl", "")
    s = Replace(s, "\bigr", "")
    s = Replace(s, "\Bigl", "")
    s = Replace(s, "\Bigr", "")
    s = Replace(s, "\,", " ")
    s = Replace(s, "\;", " ")
    s = Replace(s, "\!", "")

    ' Strip commands with one braced argument.
    s = StripOneArg(s, "mathrm")
    s = StripOneArg(s, "operatorname")
    s = StripOneArg(s, "mathcal")
    s = StripOneArg(s, "mathsf")
    s = StripOneArg(s, "mathbb")
    s = StripOneArg(s, "mathbf")
    s = StripOneArg(s, "bm")
    s = StripOneArg(s, "boldsymbol")
    s = StripOneArg(s, "text")
    s = StripOneArg(s, "emph")

    ' Project-specific macros.
    s = Replace(s, "\vw", "v_w")
    s = Replace(s, "\bw", "b_w")
    s = Replace(s, "\zz", "z")
    s = Replace(s, "\xx", "x")
    s = Replace(s, "\EE", "E")
    s = Replace(s, "\DD", "D")
    s = Replace(s, "\loss", "L")
    s = Replace(s, "\R", "R")
    s = Replace(s, "\E", "E")
    s = Replace(s, "\Var", "Var")
    s = Replace(s, "\Cov", "Cov")
    s = Replace(s, "\mse", "MSE")
    s = Replace(s, "\sgn", "sign")

    ' Greek and common symbols.
    s = Replace(s, "\alpha", "α")
    s = Replace(s, "\beta", "β")
    s = Replace(s, "\gamma", "γ")
    s = Replace(s, "\delta", "δ")
    s = Replace(s, "\epsilon", "ε")
    s = Replace(s, "\varepsilon", "ε")
    s = Replace(s, "\eta", "η")
    s = Replace(s, "\lambda", "λ")
    s = Replace(s, "\mu", "μ")
    s = Replace(s, "\pi", "π")
    s = Replace(s, "\rho", "ρ")
    s = Replace(s, "\sigma", "σ")
    s = Replace(s, "\tau", "τ")
    s = Replace(s, "\theta", "θ")
    s = Replace(s, "\kappa", "κ")
    s = Replace(s, "\Delta", "Δ")
    s = Replace(s, "\Theta", "Θ")
    s = Replace(s, "\Phi", "Φ")
    s = Replace(s, "\Sigma", "Σ")
    s = Replace(s, "\Lambda", "Λ")

    ' Relations and operators.
    s = Replace(s, "\leq", "≤")
    s = Replace(s, "\le", "≤")
    s = Replace(s, "\geq", "≥")
    s = Replace(s, "\ge", "≥")
    s = Replace(s, "\neq", "≠")
    s = Replace(s, "\ne", "≠")
    s = Replace(s, "\approx", "≈")
    s = Replace(s, "\sim", "∼")
    s = Replace(s, "\times", "×")
    s = Replace(s, "\cdot", "⋅")
    s = Replace(s, "\pm", "±")
    s = Replace(s, "\to", "→")
    s = Replace(s, "\rightarrow", "→")
    s = Replace(s, "\xrightarrow", "→")
    s = Replace(s, "\mapsto", "↦")
    s = Replace(s, "\infty", "∞")
    s = Replace(s, "\notin", "∉")
    s = Replace(s, "\in", "∈")
    s = Replace(s, "\subseteq", "⊆")
    s = Replace(s, "\subset", "⊂")
    s = Replace(s, "\forall", "∀")
    s = Replace(s, "\exists", "∃")
    s = Replace(s, "\perp", "⊥")
    s = Replace(s, "\nabla", "∇")
    s = Replace(s, "\phi", "φ")
    s = Replace(s, "\ell", "ℓ")
    s = Replace(s, "\gtrsim", "≳")
    s = Replace(s, "\lesssim", "≲")
    s = Replace(s, "\boxed", "")
    s = Replace(s, "\top", "^T")
    s = Replace(s, "\star", "*")
    s = Replace(s, "\ast", "*")
    s = Replace(s, "\cdots", "⋯")
    s = Replace(s, "\ldots", "…")

    ' Functions.
    s = Replace(s, "\Pr", "Pr")
    s = Replace(s, "\log", "log")
    s = Replace(s, "\ln", "ln")
    s = Replace(s, "\exp", "exp")
    s = Replace(s, "\min", "min")
    s = Replace(s, "\max", "max")
    s = Replace(s, "\argmax", "argmax")
    s = Replace(s, "\argmin", "argmin")

    ' Delimiters.
    s = Replace(s, "\langle", "⟨")
    s = Replace(s, "\rangle", "⟩")
    s = Replace(s, "\|", "‖")
    s = Replace(s, "\{", "{")
    s = Replace(s, "\}", "}")

    ' Structures.
    s = ConvertHatBar(s)
    s = ConvertFrac(s)
    s = ConvertSqrt(s)
    s = Replace(s, "\sum", "∑")
    s = Replace(s, "\prod", "∏")
    s = Replace(s, "\int", "∫")
    s = ConvertSubSup(s)

    ' Cleanup.
    s = Replace(s, "{", "")
    s = Replace(s, "}", "")
    s = RxReplace(s, "\\([A-Za-z]+)", "$1")
    s = RxReplace(s, "  +", " ")
    LatexToLinear = Trim(s)
End Function

Private Function IsLikelyFormulaParagraph(ByVal s As String) As Boolean
    Dim t As String
    t = Trim(s)
    If Len(t) < 3 Then
        IsLikelyFormulaParagraph = False
        Exit Function
    End If

    ' Avoid converting normal Chinese prose paragraphs.
    If HasCJK(t) Then
        IsLikelyFormulaParagraph = False
        Exit Function
    End If

    If InStr(t, "\") > 0 Then
        If InStr(t, "=") > 0 Or InStr(t, "\frac") > 0 Or InStr(t, "\sqrt") > 0 _
        Or InStr(t, "\Pr") > 0 Or InStr(t, "\sum") > 0 Or InStr(t, "\mathcal") > 0 _
        Or InStr(t, "\loss") > 0 Or InStr(t, "\Delta") > 0 Or InStr(t, "\Phi") > 0 _
        Or InStr(t, "\mathrm") > 0 Or InStr(t, "\langle") > 0 Then
            IsLikelyFormulaParagraph = True
            Exit Function
        End If
    End If

    IsLikelyFormulaParagraph = False
End Function

Private Sub BuildEquation(ByVal r As Range)
    Dim objMath As OMath
    If Len(Trim(r.Text)) = 0 Then Exit Sub
    Set objMath = r.OMaths.Add(r).OMaths(1)
    objMath.BuildUp
End Sub

Private Sub ConvertInlineDollar(ByVal scopeRng As Range)
    Dim searchRng As Range
    Dim equationText As String
    Dim convertedText As String

    Set searchRng = scopeRng.Duplicate

    With searchRng.Find
        .ClearFormatting
        .Text = "\$[!$]@\$"
        .MatchWildcards = True
        .Forward = True
        .Wrap = wdFindStop

        Do While .Execute
            If Not searchRng.InRange(scopeRng) Then Exit Do
            If Len(searchRng.Text) > 2 Then
                DoEvents
                equationText = Mid(searchRng.Text, 2, Len(searchRng.Text) - 2)
                convertedText = LatexToLinear(equationText)
                searchRng.Text = convertedText
                BuildEquation searchRng
                searchRng.Collapse wdCollapseEnd
            End If
        Loop
    End With
End Sub

Private Sub ConvertDisplayParagraphs(ByVal scopeRng As Range)
    Dim p As Paragraph
    Dim r As Range
    Dim t As String

    For Each p In scopeRng.Paragraphs
        Set r = p.Range.Duplicate
        If r.End > r.Start Then r.End = r.End - 1
        t = r.Text

        If IsLikelyFormulaParagraph(t) Then
            r.Text = LatexToLinear(t)
            BuildEquation r
        End If
    Next p
End Sub

Private Sub ConvertTableCells(ByVal scopeRng As Range)
    Dim tbl As Table
    Dim rw As Row
    Dim cel As Cell
    Dim p As Paragraph
    Dim r As Range
    Dim t As String

    For Each tbl In scopeRng.Tables
        For Each rw In tbl.Rows
            For Each cel In rw.Cells
                ConvertInlineDollar cel.Range
                For Each p In cel.Range.Paragraphs
                    Set r = p.Range.Duplicate
                    If r.End > r.Start Then r.End = r.End - 1
                    t = r.Text
                    If IsLikelyFormulaParagraph(t) Then
                        r.Text = LatexToLinear(t)
                        BuildEquation r
                    End If
                Next p
            Next cel
        Next rw
    Next tbl
End Sub

Public Sub ConvertLatexToWord_AllInSelection()
    Dim scopeRng As Range

    If Selection.Type = wdSelectionIP Then
        MsgBox "请先选中需要转换的正文范围。建议不要选封面。", vbExclamation
        Exit Sub
    End If

    Application.ScreenUpdating = False
    Set scopeRng = Selection.Range.Duplicate

    ConvertInlineDollar scopeRng
    ConvertDisplayParagraphs scopeRng
    ConvertTableCells scopeRng

    Application.ScreenUpdating = True
    MsgBox "转换完成。请抽查 (2.1)(2.2)(3.2)(4.3)-(4.13)(5.3)-(5.6)、多用户上界、符号表。", vbInformation
End Sub

