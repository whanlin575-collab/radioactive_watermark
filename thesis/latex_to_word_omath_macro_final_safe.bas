Option Explicit

' Final safe Word VBA macro for thesis formula conversion.
' Import this whole .bas file in Word VBA: Alt+F11 -> File -> Import File.
' Entry points:
'   ConvertSelectedPureFormulaOnlySafe
'   ConvertDollarFormulasOnlyInSelectionSafe
'
' Safety rules:
'   - Converts only selected pure formula text or selected $...$ fragments.
'   - Stops on CJK text, overlong ranges, or fragments without formula syntax.
'   - Does not scan or convert the whole document automatically.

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
    s = Replace(s, Chr$(13), "")
    s = Replace(s, Chr$(7), "")
    s = Replace(s, vbCr, "")
    s = Replace(s, vbLf, "")
    s = Replace(s, Chr$(11), "")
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
    If InStr(s, vbCr) > 0 Or InStr(s, vbLf) > 0 Then Exit Function

    If InStr(s, "\") > 0 Then LooksLikeLatexFormula = True: Exit Function
    If InStr(s, "_") > 0 Then LooksLikeLatexFormula = True: Exit Function
    If InStr(s, "^") > 0 Then LooksLikeLatexFormula = True: Exit Function
    If InStr(s, "=") > 0 Then LooksLikeLatexFormula = True: Exit Function
    If InStr(s, "<") > 0 Or InStr(s, ">") > 0 Then LooksLikeLatexFormula = True: Exit Function

    Set rx = CreateObject("VBScript.RegExp")
    rx.Global = False
    rx.IgnoreCase = False
    rx.Pattern = "^[A-Za-z0-9 ,.;:()""'/%+-]+$"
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

Private Function U(ByVal hexCode As Long) As String
    U = ChrW(hexCode)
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

    s = Replace(s, "\xrightarrow", U(&H2192))
    s = Replace(s, "\rightarrow", U(&H2192))
    s = Replace(s, "\mapsto", U(&H21A6))
    s = Replace(s, "\to", U(&H2192))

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
    s = Replace(s, "\Var", "Var")
    s = Replace(s, "\Cov", "Cov")
    s = Replace(s, "\Pr", "Pr")
    s = Replace(s, "\log", "log")
    s = Replace(s, "\ln", "ln")
    s = Replace(s, "\exp", "exp")
    s = Replace(s, "\min", "min")
    s = Replace(s, "\max", "max")
    s = Replace(s, "\argmax", "argmax")
    s = Replace(s, "\argmin", "argmin")
    s = Replace(s, "\R", "R")
    s = Replace(s, "\E", "E")

    s = Replace(s, "\varepsilon", U(&H3B5))
    s = Replace(s, "\epsilon", U(&H3B5))
    s = Replace(s, "\alpha", U(&H3B1))
    s = Replace(s, "\beta", U(&H3B2))
    s = Replace(s, "\gamma", U(&H3B3))
    s = Replace(s, "\delta", U(&H3B4))
    s = Replace(s, "\eta", U(&H3B7))
    s = Replace(s, "\lambda", U(&H3BB))
    s = Replace(s, "\mu", U(&H3BC))
    s = Replace(s, "\pi", U(&H3C0))
    s = Replace(s, "\rho", U(&H3C1))
    s = Replace(s, "\sigma", U(&H3C3))
    s = Replace(s, "\tau", U(&H3C4))
    s = Replace(s, "\theta", U(&H3B8))
    s = Replace(s, "\kappa", U(&H3BA))
    s = Replace(s, "\Delta", U(&H394))
    s = Replace(s, "\Theta", U(&H398))
    s = Replace(s, "\Phi", U(&H3A6))
    s = Replace(s, "\Sigma", U(&H3A3))
    s = Replace(s, "\Lambda", U(&H39B))

    s = Replace(s, "\leq", U(&H2264))
    s = Replace(s, "\le", U(&H2264))
    s = Replace(s, "\geq", U(&H2265))
    s = Replace(s, "\ge", U(&H2265))
    s = Replace(s, "\neq", U(&H2260))
    s = Replace(s, "\ne", U(&H2260))
    s = Replace(s, "\approx", U(&H2248))
    s = Replace(s, "\gtrsim", U(&H2273))
    s = Replace(s, "\lesssim", U(&H2272))
    s = Replace(s, "\sim", U(&H223C))
    s = Replace(s, "\times", U(&HD7))
    s = Replace(s, "\cdot", U(&H22C5))
    s = Replace(s, "\pm", U(&HB1))
    s = Replace(s, "\infty", U(&H221E))
    s = Replace(s, "\notin", U(&H2209))
    s = Replace(s, "\in", U(&H2208))
    s = Replace(s, "\subseteq", U(&H2286))
    s = Replace(s, "\subset", U(&H2282))
    s = Replace(s, "\forall", U(&H2200))
    s = Replace(s, "\exists", U(&H2203))
    s = Replace(s, "\perp", U(&H22A5))
    s = Replace(s, "\nabla", U(&H2207))
    s = Replace(s, "\phi", U(&H3C6))
    s = Replace(s, "\ell", U(&H2113))
    s = Replace(s, "\top", "^T")
    s = Replace(s, "\star", "*")
    s = Replace(s, "\ast", "*")
    s = Replace(s, "\cdots", U(&H22EF))
    s = Replace(s, "\ldots", U(&H2026))

    s = Replace(s, "\langle", U(&H27E8))
    s = Replace(s, "\rangle", U(&H27E9))
    s = Replace(s, "\|", U(&H2016))
    s = Replace(s, "\{", "{")
    s = Replace(s, "\}", "}")

    s = ConvertFrac(s)
    s = ConvertSqrt(s)
    s = ConvertSubSup(s)

    s = Replace(s, "{", "(")
    s = Replace(s, "}", ")")
    s = RxReplace(s, "[ ]+", " ")
    LatexToLinear = Trim$(s)
End Function

Private Function BuildMathInRange(ByVal target As Range, ByVal rawLatex As String) As Boolean
    On Error GoTo Fail

    Dim linearText As String
    Dim objMath As OMath

    rawLatex = StripDollarPair(rawLatex)
    If Len(rawLatex) = 0 Then Exit Function
    If ContainsChinese(rawLatex) Then Exit Function
    If Not LooksLikeLatexFormula(rawLatex) Then Exit Function

    linearText = LatexToLinear(rawLatex)
    If Len(linearText) = 0 Then Exit Function

    target.Text = linearText
    Set objMath = ActiveDocument.OMaths.Add(target)
    objMath.BuildUp
    BuildMathInRange = True
    Exit Function

Fail:
    BuildMathInRange = False
End Function

Public Sub ConvertSelectedPureFormulaOnlySafe()
    Dim r As Range
    Dim s As String

    If Selection.Type = wdSelectionIP Then
        MsgBox "Select one pure formula first.", vbExclamation
        Exit Sub
    End If

    Set r = Selection.Range
    s = StripDollarPair(r.Text)

    If Len(s) = 0 Then
        MsgBox "Selection is empty.", vbExclamation
        Exit Sub
    End If
    If Len(s) > MAX_PURE_FORMULA_LEN Then
        MsgBox "Selection is too long. Select one formula only.", vbExclamation
        Exit Sub
    End If
    If ContainsChinese(s) Then
        MsgBox "Selection contains CJK text. Stopped for safety.", vbExclamation
        Exit Sub
    End If
    If Not LooksLikeLatexFormula(s) Then
        MsgBox "Selection does not look like a formula. Stopped.", vbExclamation
        Exit Sub
    End If

    If BuildMathInRange(r, s) Then
        MsgBox "Formula converted.", vbInformation
    Else
        MsgBox "Conversion failed or was skipped by safety checks.", vbExclamation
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
        MsgBox "Select a document range first. Only $...$ fragments will be converted.", vbExclamation
        Exit Sub
    End If

    Set baseRange = Selection.Range
    workText = baseRange.Text

    If Len(workText) > MAX_SELECTION_SCAN_LEN Then
        MsgBox "Selection is too long. Process smaller sections.", vbExclamation
        Exit Sub
    End If

    Set rx = CreateObject("VBScript.RegExp")
    rx.Global = True
    rx.IgnoreCase = False
    rx.Pattern = "\$([^$]{1," & CStr(MAX_DOLLAR_FORMULA_LEN) & "})\$"
    Set matches = rx.Execute(workText)

    If matches.Count = 0 Then
        MsgBox "No $...$ formula fragments found.", vbInformation
        Exit Sub
    End If

    For i = matches.Count - 1 To 0 Step -1
        Set m = matches.Item(i)
        formulaText = Mid$(m.Value, 2, Len(m.Value) - 2)

        If InStr(formulaText, vbCr) > 0 Or InStr(formulaText, vbLf) > 0 Then
            skippedCount = skippedCount + 1
        ElseIf ContainsChinese(formulaText) Or Not LooksLikeLatexFormula(formulaText) Then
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

    MsgBox "Done. Converted: " & convertedCount & "; skipped: " & skippedCount & ".", vbInformation
End Sub
