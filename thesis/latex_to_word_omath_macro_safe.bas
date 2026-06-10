Option Explicit

' ================================================================
' SafeLatexToWordOMath.bas
' Purpose:
'   Safely convert only explicit LaTeX formula fragments to Word OMath.
'
' Safe entry points:
'   1. ConvertSelectedPureFormulaOnlySafe
'      Converts the current selection only when it is a pure formula.
'
'   2. ConvertDollarFormulasOnlyInSelectionSafe
'      Converts only $...$ fragments inside the current selection.
'
' Safety policy:
'   - Never converts a whole paragraph by heuristic.
'   - Stops when the selected fragment contains CJK text.
'   - Stops when the fragment is too long.
'   - Stops when the fragment does not contain formula-like syntax.
'   - Does not run automatically and does not scan the whole document.
' ================================================================

Private Const MAX_PURE_FORMULA_LEN As Long = 800
Private Const MAX_DOLLAR_FORMULA_LEN As Long = 500
Private Const MAX_SELECTION_SCAN_LEN As Long = 60000

Private Function RxReplace(ByVal s As String, ByVal pattern As String, ByVal repl As String) As String
    Dim rx As Object
    Set rx = CreateObject("VBScript.RegExp")
    rx.Global = True
    rx.IgnoreCase = False
    rx.Pattern = pattern
    RxReplace = rx.Replace(s, repl)
End Function

Private Function CleanRangeText(ByVal s As String) As String
    s = Replace(s, Chr(13), "")
    s = Replace(s, Chr(7), "")
    s = Replace(s, vbCr, "")
    s = Replace(s, vbLf, "")
    s = Replace(s, Chr(11), "")
    CleanRangeText = Trim$(s)
End Function

Public Function ContainsChinese(ByVal s As String) As Boolean
    Dim i As Long
    Dim code As Long

    For i = 1 To Len(s)
        code = AscW(Mid$(s, i, 1))
        If code < 0 Then code = code + 65536
        If (code >= &H3400 And code <= &H9FFF) Or _
           (code >= &HF900 And code <= &HFAFF) Then
            ContainsChinese = True
            Exit Function
        End If
    Next i

    ContainsChinese = False
End Function

Public Function HasCJK(ByVal s As String) As Boolean
    HasCJK = ContainsChinese(s)
End Function

Private Function StripDollarPair(ByVal s As String) As String
    s = CleanRangeText(s)
    If Len(s) >= 2 Then
        If Left$(s, 1) = "$" And Right$(s, 1) = "$" Then
            s = Mid$(s, 2, Len(s) - 2)
        End If
    End If
    StripDollarPair = Trim$(s)
End Function

Private Function LooksLikeLatexFormula(ByVal s As String) As Boolean
    Dim rx As Object
    s = Trim$(s)

    If Len(s) = 0 Then Exit Function
    If ContainsChinese(s) Then Exit Function

    If InStr(s, "\") > 0 Then LooksLikeLatexFormula = True: Exit Function
    If InStr(s, "_") > 0 Then LooksLikeLatexFormula = True: Exit Function
    If InStr(s, "^") > 0 Then LooksLikeLatexFormula = True: Exit Function
    If InStr(s, "=") > 0 Then LooksLikeLatexFormula = True: Exit Function
    If InStr(s, "<") > 0 Or InStr(s, ">") > 0 Then LooksLikeLatexFormula = True: Exit Function

    Set rx = CreateObject("VBScript.RegExp")
    rx.Global = False
    rx.IgnoreCase = False
    rx.Pattern = "(^|[^A-Za-z])(AUC|TPR|FPR|PSNR|LPIPS|VSR|FID|LoRA|SDXL|SD3)([^A-Za-z]|$)"
    If rx.Test(s) And (InStr(s, "\%") > 0 Or InStr(s, "%") > 0) Then
        LooksLikeLatexFormula = True
        Exit Function
    End If

    rx.Pattern = "^[A-Za-z0-9 ,.;:，。；：、()（）""'/-]+$"
    If rx.Test(s) Then
        LooksLikeLatexFormula = False
    End If
End Function

Private Function StripOneArg(ByVal s As String, ByVal cmd As String) As String
    Dim oldS As String
    Do
        oldS = s
        s = RxReplace(s, "\\" & cmd & "\{([^{}]*)\}", "$1")
    Loop While s <> oldS
    StripOneArg = s
End Function

Private Function ConvertFrac(ByVal s As String) As String
    Dim oldS As String
    Do
        oldS = s
        s = RxReplace(s, "\\frac\{([^{}]*)\}\{([^{}]*)\}", "($1)/($2)")
        s = RxReplace(s, "\\tfrac\{([^{}]*)\}\{([^{}]*)\}", "($1)/($2)")
        s = RxReplace(s, "\\dfrac\{([^{}]*)\}\{([^{}]*)\}", "($1)/($2)")
    Loop While s <> oldS
    ConvertFrac = s
End Function

Private Function ConvertSqrt(ByVal s As String) As String
    Dim oldS As String
    Do
        oldS = s
        s = RxReplace(s, "\\sqrt\{([^{}]*)\}", "sqrt($1)")
    Loop While s <> oldS
    ConvertSqrt = s
End Function

Private Function ConvertSubSup(ByVal s As String) As String
    s = RxReplace(s, "_\{([^{}]*)\}", "_$1")
    s = RxReplace(s, "\^\{([^{}]*)\}", "^$1")
    ConvertSubSup = s
End Function

Public Function LatexToLinear(ByVal s As String) As String
    s = StripDollarPair(s)

    s = Replace(s, "\(", "")
    s = Replace(s, "\)", "")
    s = Replace(s, "\[", "")
    s = Replace(s, "\]", "")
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

    s = Replace(s, "\xrightarrow", "→")
    s = Replace(s, "\rightarrow", "→")
    s = Replace(s, "\mapsto", "↦")
    s = Replace(s, "\to", "→")

    s = Replace(s, "\left", "")
    s = Replace(s, "\right", "")
    s = Replace(s, "\bigl", "")
    s = Replace(s, "\bigr", "")
    s = Replace(s, "\Bigl", "")
    s = Replace(s, "\Bigr", "")
    s = Replace(s, "\,", " ")
    s = Replace(s, "\;", " ")
    s = Replace(s, "\!", "")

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

    s = Replace(s, "\varepsilon", "ε")
    s = Replace(s, "\epsilon", "ε")
    s = Replace(s, "\alpha", "α")
    s = Replace(s, "\beta", "β")
    s = Replace(s, "\gamma", "γ")
    s = Replace(s, "\delta", "δ")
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

    s = Replace(s, "\rightarrow", "→")
    s = Replace(s, "\xrightarrow", "→")
    s = Replace(s, "\mapsto", "↦")
    s = Replace(s, "\to", "→")
    s = Replace(s, "\leq", "≤")
    s = Replace(s, "\le", "≤")
    s = Replace(s, "\geq", "≥")
    s = Replace(s, "\ge", "≥")
    s = Replace(s, "\neq", "≠")
    s = Replace(s, "\ne", "≠")
    s = Replace(s, "\approx", "≈")
    s = Replace(s, "\gtrsim", "≳")
    s = Replace(s, "\lesssim", "≲")
    s = Replace(s, "\sim", "∼")
    s = Replace(s, "\times", "×")
    s = Replace(s, "\cdot", "⋅")
    s = Replace(s, "\pm", "±")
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
    s = Replace(s, "\top", "^T")
    s = Replace(s, "\star", "*")
    s = Replace(s, "\ast", "*")
    s = Replace(s, "\cdots", "⋯")
    s = Replace(s, "\ldots", "…")

    s = Replace(s, "\Pr", "Pr")
    s = Replace(s, "\log", "log")
    s = Replace(s, "\ln", "ln")
    s = Replace(s, "\exp", "exp")
    s = Replace(s, "\min", "min")
    s = Replace(s, "\max", "max")
    s = Replace(s, "\argmax", "argmax")
    s = Replace(s, "\argmin", "argmin")

    s = Replace(s, "\langle", "⟨")
    s = Replace(s, "\rangle", "⟩")
    s = Replace(s, "\|", "‖")
    s = Replace(s, "\{", "{")
    s = Replace(s, "\}", "}")

    s = ConvertFrac(s)
    s = ConvertSqrt(s)
    s = ConvertSubSup(s)

    s = Replace(s, "{", "(")
    s = Replace(s, "}", ")")
    s = RxReplace(s, "\s+", " ")
    LatexToLinear = Trim$(s)
End Function

Private Function BuildMathInRange(ByVal target As Range, ByVal rawLatex As String) As Boolean
    Dim linearText As String
    Dim objMath As OMath

    rawLatex = StripDollarPair(rawLatex)
    If Len(rawLatex) = 0 Then Exit Function
    If ContainsChinese(rawLatex) Then Exit Function
    If Not LooksLikeLatexFormula(rawLatex) Then Exit Function

    linearText = LatexToLinear(rawLatex)
    If Len(linearText) = 0 Then Exit Function

    target.Text = linearText
    Set objMath = target.OMaths.Add(target)
    objMath.BuildUp
    BuildMathInRange = True
End Function

Public Sub ConvertSelectedPureFormulaOnlySafe()
    Dim r As Range
    Dim s As String

    If Selection.Type = wdSelectionIP Then
        MsgBox "请先选中一段纯公式，不要包含中文正文。", vbExclamation
        Exit Sub
    End If

    Set r = Selection.Range
    s = StripDollarPair(r.Text)

    If Len(s) = 0 Then
        MsgBox "选区为空。", vbExclamation
        Exit Sub
    End If

    If Len(s) > MAX_PURE_FORMULA_LEN Then
        MsgBox "选区过长。为防止正文被误转，请只选中单个纯公式。", vbExclamation
        Exit Sub
    End If

    If ContainsChinese(s) Then
        MsgBox "选区包含中文正文。为防止整段变成公式，已停止。", vbExclamation
        Exit Sub
    End If

    If Not LooksLikeLatexFormula(s) Then
        MsgBox "选区不像 LaTeX 公式，已停止。", vbExclamation
        Exit Sub
    End If

    If BuildMathInRange(r, s) Then
        MsgBox "纯公式选区转换完成。", vbInformation
    Else
        MsgBox "转换未执行：公式检查未通过。", vbExclamation
    End If
End Sub

Public Sub ConvertDollarFormulasOnlyInSelectionSafe()
    Dim baseRange As Range
    Dim workText As String
    Dim rx As Object
    Dim matches As Object
    Dim m As Object
    Dim i As Long
    Dim formulaText As String
    Dim formulaRange As Range
    Dim convertedCount As Long
    Dim skippedCount As Long

    If Selection.Type = wdSelectionIP Then
        MsgBox "请先选中需要处理的正文范围。本宏只转换其中的 $...$ 片段。", vbExclamation
        Exit Sub
    End If

    Set baseRange = Selection.Range
    workText = baseRange.Text

    If Len(workText) > MAX_SELECTION_SCAN_LEN Then
        MsgBox "选区过长。请分章节或分段运行，避免误处理。", vbExclamation
        Exit Sub
    End If

    Set rx = CreateObject("VBScript.RegExp")
    rx.Global = True
    rx.IgnoreCase = False
    rx.Pattern = "\$([^$\r\n]{1," & CStr(MAX_DOLLAR_FORMULA_LEN) & "})\$"
    Set matches = rx.Execute(workText)

    If matches.Count = 0 Then
        MsgBox "选区内没有找到 $...$ 公式片段。", vbInformation
        Exit Sub
    End If

    ' Work from end to start so range positions stay valid after replacements.
    For i = matches.Count - 1 To 0 Step -1
        Set m = matches.Item(i)
        formulaText = Mid$(m.Value, 2, Len(m.Value) - 2)

        If ContainsChinese(formulaText) Or Not LooksLikeLatexFormula(formulaText) Then
            skippedCount = skippedCount + 1
        Else
            Set formulaRange = ActiveDocument.Range( _
                Start:=baseRange.Start + m.FirstIndex, _
                End:=baseRange.Start + m.FirstIndex + m.Length)

            If BuildMathInRange(formulaRange, formulaText) Then
                convertedCount = convertedCount + 1
            Else
                skippedCount = skippedCount + 1
            End If
        End If
    Next i

    MsgBox "转换完成：" & convertedCount & " 个；跳过：" & skippedCount & " 个。", vbInformation
End Sub
