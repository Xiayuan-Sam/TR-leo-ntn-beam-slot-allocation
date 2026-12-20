"""Portable PDF build for machines with Pandoc and LibreOffice but no TeX installation."""
import os
import sys
from collections import Counter
from pathlib import Path
import re
import subprocess
import tempfile
import zipfile

from lxml import etree as ET

ROOT = Path(__file__).resolve().parent


def portable_source():
    """Expand this report's cross-references, algorithms and tables for Pandoc."""
    main = (ROOT / "main.tex").read_text()
    s = main[main.index(r"\input{sections/executive_summary}"):]
    while r"\input{" in s:
        s = re.sub(r"\\input\{(.*?)\}", lambda m: (ROOT / (m[1]+".tex")).read_text(), s)
    s = s.replace(r"\FloatBarrier","").replace(r"$^\circ$", "°")
    commands = main + (ROOT / "generated/metrics.tex").read_text()
    for key, body in re.findall(r"\\newcommand\{\\(\w+)\}\{(.+)\}", commands):
        s = re.sub(r"\\"+key+r"(?![A-Za-z])(?:\{\})?", lambda m: " "+body if key=="IMax" else body, s)
    refs, counters = {}, Counter()
    sources = re.findall(r"\\bibitem\{(.*?)\}", s)
    s = re.sub(r"\\cite\{(.*?)\}", lambda m: "["+", ".join(str(sources.index(k)+1) for k in m[1].split(","))+"]", s)
    s = re.sub(r"\\bibitem\{(.*?)\}\s*", lambda m: r"\textbf{["+str(sources.index(m[1])+1)+"]} ", s)
    s = s.replace(r"\begin{thebibliography}{99}",r"\section*{References}").replace(r"\end{thebibliography}","")
    s = s.replace(r"\footnotesize\begin",r"\begin")
    s = re.sub(r"\\(?:addcontentsline|addtocounter|setlength|FloatBarrier|clearpage|appendix|tableofcontents|listoffigures|listoftables|footnotesize|small|centering|sloppy).*$","",s,flags=re.M)
    s = s.replace(r"\end{document}","").replace(r"\newline"," ")
    s = re.sub(r"\\path\{(.*?)\}",lambda m:r"\texttt{"+m[1].replace("_",r"\_")+"}",s)
    s = re.sub(r"\\begin\{(?:tabularx|longtable|tabular)\}.*?\n(.*?)\\end\{(?:tabularx|longtable|tabular)\}",
               lambda m: r"\begin{tabular}{"+("l"*(1+m[1].split(r"\\")[0].count("&")))+"}\n"+m[1]+r"\end{tabular}",s,flags=re.S)
    s = re.sub(r"\\begin\{lstlisting\}.*",r"\\begin{verbatim}",s).replace(r"\end{lstlisting}",r"\end{verbatim}")
    s = re.sub(r"\\includegraphics\[.*?\]\{(.*?)\}",r"\n\\includegraphics[width=5.85in]{../results/\1}\n",s)
    s = re.sub(r"\\begin\{(table|figure|algorithm)\}\[.*?\]\s*\\caption\{(.*)\}\s*\\label\{(.*?)\}",
               lambda m: "\n"+r"\paragraph{"+m[1].title()+r" \ref{"+m[3]+r"}. "+m[2]+"}\n"+r"\label{"+m[3]+"}\n",s)
    # Figures place the caption after the graphic.
    s = re.sub(r"\\begin\{figure\}.*","",s)
    s = re.sub(r"\\caption\{(.*)\}\s*\\label\{(.*?)\}",lambda m:r"\textit{Figure \ref{"+m[2]+"}. "+m[1]+"}\n"+r"\label{"+m[2]+"}",s)
    s = re.sub(r"\\end\{(?:table|figure|algorithm)\}","\n",s)
    def lemma(m):
        counters["lemma"] += 1
        return r"\paragraph{Lemma "+str(counters["lemma"])+". "+m[1]+"}"
    s = re.sub(r"\\begin\{lemma\}\[(.*)\]",lemma,s)
    s = s.replace(r"\begin{proof}[Proof sketch]",r"\textit{Proof sketch.} ").replace(r"\end{lemma}","").replace(r"\end{proof}","")
    def algorithm(match):
        # Split inline \If ... \State ... \EndIf before parsing braced arguments.
        steps=re.split(r"(?=\\(?:Require|State|If|For|While|Else|EndIf|EndFor|EndWhile)\b)",match[1])
        result=[]
        depth=0
        line=0
        for step in steps:
            if not step.strip():
                continue
            command, value=re.fullmatch(r"\\(\w+)\s*(.*)",step.strip(),re.S).groups()
            if command.startswith("End") or command=="Else":
                depth-=1
            if command=="Require":
                value=r"\textbf{Require} "+value
            elif command in ("If","For","While"):
                value=r"\textbf{"+command.lower()+"} "+value[1:-1]
            elif command=="Else" or command.startswith("End"):
                value=r"\textbf{"+command.replace("End","end ").lower()+"}"
            else:
                value=value.replace(r"\Return",r"\textbf{return}")
            if command!="Require":
                line+=1
                value=str(line)+r".~~"+value
            result.append("AlgoStep"+str(depth)+" "+value)
            if command in ("If","For","While","Else"):
                depth+=1
        if depth!=0:
            raise ValueError("Unbalanced algorithm")
        return "\n\n"+"\n\n".join(result)+"\n\n"
    s = re.sub(r"\\begin\{algorithmic\}\[1\](.*?)\\end\{algorithmic\}",algorithm,s,flags=re.S)
    # Number every equation, including unlabelled displays and each row of align.
    def display(match):
        rows = match[2].split(r"\\") if match[1] == "align" else [match[2]]
        result = []
        for row in rows:
            if match[1] == "align":
                row = row.replace("&&", r"\qquad ").replace("&", " ")
            tag = ""
            if r"\nonumber" not in row:
                counters["eq"] += 1
                tag = str(counters["eq"])
                for key in re.findall(r"\\label\{(.*?)\}", row):
                    refs[key] = tag
            expr = re.sub(r"\\label\{.*?\}|\\nonumber", "", row).strip()
            # Writer treats a literal "int" in a math run as an integral.
            expr = expr.replace(r"\texttt{int\_cnt}", r"\mathrm{i}\mathrm{n}\mathrm{t}_{\mathrm{cnt}}")
            result.append(r"\[" + expr + r"\]" + "\n\nDisplayTag" + tag)
        return "\n\n" + "\n\n".join(result) + "\n\n"
    s = re.sub(r"\\begin\{(align|equation)\}(.*?)\\end\{\1\}", display, s, flags=re.S)
    def label(m):
        if m[1] in ("sec:scope","sec:related","sec:robustness"):
            refs[m[1]] = {"sec:scope":"1.2","sec:related":"1.4","sec:robustness":"6.11"}[m[1]]
            return ""
        kind = m[1].split(":")[0]
        counters[kind] += 1
        number = str(counters[kind])
        if kind == "app":
            number = chr(64+counters[kind])
        refs[m[1]] = number
        return ""
    s = re.sub(r"\\label\{(.*?)\}", label, s)
    s = re.sub(r"\\(eqref|ref)\{(.*?)\}",lambda m:"("+refs[m[2]]+")" if m[1]=="eqref" else refs[m[2]],s)
    def heading(m):
        if m[2]:
            return m[0]
        if m[1]=="section":
            counters["h"]+=1
            counters["sub"]=0
        else:
            counters["sub"]+=1
        top=counters["h"]
        code=str(top) if top<=9 else chr(top-9+64)
        if counters["sub"]:
            code+="."+str(counters["sub"])
        return m[0]+code+"~~"
    s=re.sub(r"\\(section|subsection)(\*?)\{", heading,s)
    s = s.replace("5.85in]{../results/tech_report_flow", "5.65in]{../results/tech_report_flow")
    cover = re.search(r"\\begin\{tabularx\}.*?\n(.*?)\\end\{tabularx\}",main,re.S)[1]
    title = re.search(r"\\title\{\\textbf\{(.*)\}\}",main)[1].replace(r"\\"," ")
    author = re.search(r"pdfauthor=\{(.*?)\}",main)[1]
    return (r"\title{"+title+"}\n"+r"\author{"+author+"}\n"+r"\date{December 20, 2026}"+'\n'+
            r"\begin{document}"+'\n'+r"\begin{tabular}{ll}"+'\n'+cover+r"\end{tabular}"+"\n\n"+s+"\n"+r"\end{document}")


W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def child(node, tag, **attrs):
    item = node.find(W+tag)
    if item is None:
        item = ET.SubElement(node,W+tag)
        if tag in ("rPr","pPr","trPr"):
            node.insert(0,item)
    for attr,value in attrs.items():
        item.set(W+attr,str(value))
    return item


FONT_DIR = Path("/usr/share/javascript/mathjax/fonts/HTML-CSS/TeX/otf")
ROMAN = "MathJax_Main" if FONT_DIR.is_dir() else "Latin Modern Roman;Liberation Serif"
MATH = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
WIDTH = 9354  # A4 with 22.5 mm margins, in twips


def add(node, tag, **attrs):
    return ET.SubElement(node, W+tag, {W+k:str(v) for k,v in attrs.items()})


def text_run(p, text, size=22, bold=False, italic=False):
    r = add(p, "r")
    props = child(r, "rPr")
    child(props,"sz",val=size)
    if bold:
        child(props,"b")
    if italic:
        child(props,"i")
    t=child(r,"t")
    t.set("{http://www.w3.org/XML/1998/namespace}space","preserve")
    t.text=text
    return r


def paragraph_text(p):
    return "".join(t.text or "" for t in p.iter() if t.tag in (W+"t", MATH+"t"))


def rule(pr, edge, width=6):
    child(pr,edge,val="single",sz=width,color="000000",space=0)


def running_titles(content, sect):
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    child(sect,"titlePg")
    for tag, kind in [("hdr","header"),("ftr","footer")]:
        part = ET.Element(W+tag, nsmap={"w":W[1:-1]})
        p=add(part,"p")
        pr=child(p,"pPr")
        child(pr,"spacing",before=0,after=0)
        if kind=="header":
            rule(child(pr, "pBdr"),"bottom",4)
            child(child(pr,"tabs"),"tab",val="right",pos=WIDTH)
            text_run(p,"Technical Report TR-LEO-HDFDD-2026-01",20)
            add(add(p,"r"),"tab")
            text_run(p,"Beam–Slot Allocation for LEO NTN HD-FDD",20)
        else:
            child(pr,"jc",val="center")
            text_run(p,"Page ",20)
            add(p,"fldSimple",instr="PAGE")
            text_run(p," of ",20)
            add(p,"fldSimple",instr="NUMPAGES")
        file=kind+"1.xml"
        content["word/"+file]=ET.tostring(part)
        for name,element,attrs in [
            ("word/_rels/document.xml.rels","Relationship",
             dict(Id="report"+kind,Type=rel+"/"+kind,Target=file)),
            ("[Content_Types].xml","Override",dict(PartName="/word/"+file,
             ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml."+kind+"+xml"))]:
            tree=ET.fromstring(content[name])
            ET.SubElement(tree, "{"+tree.nsmap[None]+"}"+element, attrs)
            content[name]=ET.tostring(tree)
        child(sect,kind+"Reference",type="default").set("{"+rel+"}id","report"+kind)


def typeset_tables(doc):
    for table in doc.iter(W+"tbl"):
        columns = table.findall(W+"tblGrid/"+W+"gridCol")
        n=len(columns)
        rows=table.findall(W+"tr")
        head=paragraph_text(rows[0])
        cover=head.startswith("Report number")
        long_table=head.startswith(("Acronym","Symbol","Column(s)","ParameterDefault"))
        widths = {2:[31,69],3:[27,34,39],5:[13,24,25,26,12],7:[23,12,13,14,14,12,12],
                  8:[23,13,13,14,10,11,8,8],9:[17,12,12,11,11,8,11,11,7],
                  10:[7,10,9,9,9,10,11,10,10,15]}.get(n,[1]*n)
        for prefix,sizes in [
            ("Report number",[20,80]),("Start times",[17,24,9,11,11,8,20]),
            ("ParameterValue",[22,9,12,15,13,17,12]),("Closest work",[26,35,39]),
            ("Acronym",[22,78]),("Symbol",[25,75]),("File",[39,61]),
            ("Artifact",[43,57]),("Figure file",[44,56]),("Column(s)",[37,63]),
            ("ParameterMeaning",[22,40,38]),("ParameterDefault",[30,22,48])]:
            if head.startswith(prefix):
                widths=sizes
        tp=child(table,"tblPr")
        w=round(WIDTH*.92) if cover else WIDTH
        child(tp,"tblW",type="dxa",w=w)
        child(tp,"jc",val="center")
        child(tp,"tblLayout",type="fixed")
        borders=child(tp,"tblBorders")
        for side in ("left","right","insideH","insideV"):
            child(borders,side,val="nil")
        rule(borders,"top")
        rule(borders,"bottom")
        for side in ("left","right"):
            child(child(tp,"tblCellMar"),side,w=38 if n>4 else 60,type="dxa")
        for col,weight in zip(columns,widths):
            col.set(W+"w",str(round(w*weight/sum(widths))))
        for i,row in enumerate(rows):
            child(child(row,"trPr"),"cantSplit")
            if not i and not cover:
                child(child(row,"trPr"),"tblHeader")
            for j,cell in enumerate(row.findall(W+"tc")):
                pr=child(cell,"tcPr")
                child(pr,"tcW",w=columns[j].get(W+"w"),type="dxa")
                if i==0 and not cover:
                    rule(child(pr,"tcBorders"),"bottom",4)
                for p in cell.iter(W+"p"):
                    pp=child(p,"pPr")
                    gap=22 if cover else 32
                    child(pp,"spacing",before=gap,after=gap,line=240,lineRule="auto")
                    if i < len(rows)-1 and not long_table:
                        child(pp,"keepNext")
                    if n>4 and j and not (j==1 and head.startswith("Start times")):
                        child(pp,"jc",val="right")
                    for run in p.iter(W+"r"):
                        rp=child(run,"rPr")
                        child(rp,"sz",val=22 if cover else (19 if n<=8 else 17))
                        if i==0 and not cover:
                            child(rp,"b")


def add_index(body, anchor, groups):
    pos=body.index(anchor)
    for index,(heading,entries) in enumerate(groups):
        title=ET.Element(W+"p")
        pr=child(title,"pPr")
        if index<2:
            child(pr,"pageBreakBefore")
        child(pr,"spacing",before=360 if index==2 else 0,after=220)
        child(pr,"keepNext")
        text_run(title,heading,32,bold=True)
        body.insert(pos,title)
        pos+=1
        for text,link,section in entries:
            row=ET.Element(W+"p")
            pr=child(row,"pPr")
            child(pr,"spacing",before=165 if section else 0,after=0,line=242,lineRule="auto")
            indent=0 if section else 330
            child(pr,"ind",left=indent+(480 if index else 0),right=380,hanging=480 if index else 0)
            child(child(pr,"tabs"),"tab",val="right",pos=WIDTH,leader="none" if section else "dot")
            href=add(row,"hyperlink",anchor=link)
            text_run(href,text,22 if not index else 20,bold=section)
            add(add(row,"r"),"tab")
            add(row,"fldSimple",instr='PAGEREF "'+link+'" ')
            body.insert(pos,row)
            pos+=1


def typeset_paragraphs(body):
    toc,figures,tables=[],[],[]
    references=False
    first=None
    for p in body.findall(W+"p"):
        text=paragraph_text(p)
        if text=="References":
            references=True
        pr=child(p,"pPr")
        style=pr.find(W+"pStyle")
        kind=style.get(W+"val") if style is not None else ""
        child(pr,"spacing",before=0,after=0,line=247,lineRule="auto")
        if kind in ("Author","Date","Title"):
            child(pr,"jc",val="center")
            if kind=="Title":
                child(pr,"spacing",before=720,after=380,line=440,lineRule="exact")
                # Preserve the explicit title break in main.tex and the original wrap.
                t=p.find(".//"+W+"t")
                lines=text.replace(" and Cross-"," and\nCross-").replace(" for Regenerative"," \nfor Regenerative").splitlines()
                t.text=lines[0]
                for line in lines[1:]:
                    add(add(p,"r"),"br")
                    text_run(p,line.strip(),34,True)
            elif kind=="Author":
                names,help_line=text.split(" with assistance from ")
                p.find(".//"+W+"t").text=names
                add(add(p,"r"),"br")
                text_run(p,"With assistance from "+help_line,24,italic=True)
            else:
                child(pr,"spacing",before=240,after=4740)
            continue
        if text.startswith("AlgoStep"):
            marker=re.match(r"AlgoStep(\d+) ",text)
            t=p.find(".//"+W+"t")
            t.text=t.text[marker.end():]
            child(pr,"ind",left=180+int(marker[1])*275)
            child(pr,"spacing",before=10,after=10)
            nxt=p.getnext()
            if nxt is not None and paragraph_text(nxt).startswith("AlgoStep"):
                child(pr,"keepNext")
            else:
                rule(child(pr,"pBdr"),"bottom")
                child(pr,"spacing",after=200)
            continue
        if text.startswith("DisplayTag"):
            # Center the preceding display independently of the right-aligned number.
            equation=p.getprevious()
            tag=text[len("DisplayTag"):]
            block=equation.find(MATH+"oMathPara")
            if block is None:
                raise ValueError("Missing display before "+text)
            epr=child(equation,"pPr")
            tabs=child(epr,"tabs")
            add(tabs,"tab",val="center",pos=WIDTH//2)
            add(tabs,"tab",val="right",pos=WIDTH)
            child(epr,"spacing",before=100,after=100)
            child(epr,"jc",val="left")
            equation.remove(block)
            add(add(equation,"r"),"tab")
            equation.append(block.find(MATH+"oMath"))
            if tag:
                add(add(equation,"r"),"tab")
                text_run(equation,"("+tag+")")
            else:
                child(epr,"keepNext")
            body.remove(p)
            continue
        caption=re.match(r"^(Figure|Table|Algorithm) (\d+)\. (.*)",text)
        if kind=="Heading1" or (kind=="Heading2" and re.match(r"^[\dA-C]+\.\d+",text)) or caption:
            ident=str(10000+body.index(p))
            name="ReportItem"+ident
            p.insert(1,ET.Element(W+"bookmarkStart",{W+"id":ident,W+"name":name}))
            add(p,"bookmarkEnd",id=ident)
            if caption:
                if caption[1]!="Algorithm":
                    entries=figures if caption[1]=="Figure" else tables
                    entries.append((caption[2]+"\u2003"+caption[3],name,False))
            else:
                toc.append((text.replace("\xa0"," "),name,kind=="Heading1"))
                if text=="Acronyms and Notation":
                    first=p.getprevious()
        if caption:
            child(pr,"pStyle",val="Normal")
            child(pr,"jc",val="center" if len(text)<83 else "both")
            child(pr,"spacing",before=200,after=140)
            if caption[1]=="Algorithm":
                rule(child(pr,"pBdr"),"top")
                rule(child(pr,"pBdr"),"bottom",4)
                child(pr,"jc",val="left")
                child(pr,"spacing",before=220,after=70)
            if caption[1]!="Figure":
                child(pr,"keepNext")
            child(pr,"keepLines")
            # The caption label is bold, the descriptive text stays roman.
            for r in list(p.findall(W+"r")):
                rp=child(r,"rPr")
                child(rp,"i",val=0)
                child(rp,"sz",val=20)
            r=p.find(W+"r")
            t=r.find(W+"t")
            t.text=t.text[len(caption[1])+len(caption[2])+3:]
            label=text_run(p,caption[1]+" "+caption[2]+". ",20,True)
            p.insert(p.index(r),label)
        elif kind=="Heading4":
            # article.cls uses a run-in heading for \paragraph.
            child(pr,"pStyle",val="Normal")
            child(pr,"spacing",before=240,after=0)
            for r in p.findall(W+"r"):
                child(child(r,"rPr"),"b")
            nxt=p.getnext()
            if nxt is not None and nxt.tag==W+"p" and nxt.find(MATH+"oMathPara") is None and nxt.find(".//"+W+"numPr") is None:
                text_run(p,"\u2003")
                for item in list(nxt):
                    if item.tag!=W+"pPr":
                        p.append(item)
                body.remove(nxt)
                child(pr,"jc",val="both")
            else:
                child(pr,"keepNext")
        elif kind.startswith("Heading"):
            child(pr,"keepNext")
            child(pr,"keepLines")
            newpage=(kind=="Heading1" and text.startswith(("Executive Summary","Acronyms and Notation","1\u00a0","A\u00a0","References")))
            child(pr,"spacing",before=0 if newpage else 320,after=190 if kind=="Heading1" else 130)
            if newpage:
                child(pr,"pageBreakBefore")
        elif p.find(".//"+W+"drawing") is not None:
            child(pr,"jc",val="center")
            child(pr,"spacing",before=240)
            child(pr,"keepNext")
        elif kind=="SourceCode":
            edges=child(pr,"pBdr")
            for edge in ("left","right","top","bottom"):
                child(edges,edge,val="single",sz=4,color="000000",space=4)
            child(pr,"spacing",before=220,after=220)
            child(pr,"ind",left=120,right=120)
        else:
            if p.getprevious() is not None and p.getprevious().tag==W+"tbl":
                child(pr,"spacing",before=220)
            child(pr,"jc",val="both")
            if references:
                child(pr,"spacing",before=100)
                child(pr,"ind",left=420,hanging=420)
            elif kind=="BodyText" and p.find(MATH+"oMathPara") is None:
                child(pr,"ind",firstLine=330)
            elif pr.find(W+"numPr") is not None:
                child(pr,"spacing",before=45,after=45)
    add_index(body,first,[("Contents",toc),("List of Figures",figures),("List of Tables",tables)])


def style_docx(path):
    with zipfile.ZipFile(path) as z:
        content = {k:z.read(k) for k in z.namelist()}
    doc = ET.fromstring(content["word/document.xml"])
    sect = doc.find(".//"+W+"sectPr")
    child(sect,"pgSz",w=11906,h=16838)
    child(sect,"pgMar",left=1276,right=1276,top=1276,bottom=1276,header=495,footer=640)
    running_titles(content,sect)
    typeset_tables(doc)
    typeset_paragraphs(doc.find(W+"body"))
    styles=ET.fromstring(content["word/styles.xml"])
    for st in styles.iter(W+"style"):
        name=st.get(W+"styleId","")
        if name in ("VerbatimChar","SourceCode"):
            rp=child(st,"rPr")
            child(rp,"rFonts").attrib.clear()
            child(rp,"rFonts",ascii="Liberation Mono",hAnsi="Liberation Mono")
            child(rp,"sz",val=18)
        if name in ("Normal","Title","Author","Date","Hyperlink") or name.startswith("Heading"):
            rp=child(st,"rPr")
            child(rp,"rFonts").attrib.clear()
            child(rp,"rFonts",ascii=ROMAN,hAnsi=ROMAN)
            child(rp,"sz",val={"Title":34,"Heading1":32,"Heading2":24,"Date":24,"Author":24}.get(name,22))
            child(rp,"color",val="00008C" if name=="Hyperlink" else "000000")
            if name in ("Author","Date"):
                child(rp,"b",val=0)
            if name=="Title" or name.startswith("Heading"):
                child(rp,"b")
    content["word/styles.xml"]=ET.tostring(styles)
    content["word/document.xml"]=ET.tostring(doc)
    with zipfile.ZipFile(path,"w",zipfile.ZIP_DEFLATED) as z:
        for name,data in content.items():
            z.writestr(name,data)


def build(folder):
    src=folder/"main.tex"
    src.write_text(portable_source())
    doc=folder/"main.docx"
    subprocess.run(["pandoc","-f","latex","-o",doc,src],cwd=ROOT,check=True)
    style_docx(doc)
    return doc


def main():
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        doc=build(folder)
        env = dict(os.environ, HOME=str(folder), XDG_RUNTIME_DIR=str(folder))
        # The private profile can use the TeX faces included with MathJax.
        if FONT_DIR.is_dir():
            (folder / ".fonts").symlink_to(FONT_DIR, target_is_directory=True)
        proc=subprocess.run(["libreoffice","-env:UserInstallation="+(folder/"profile").as_uri(),
                        "--headless","--convert-to","pdf","--outdir",folder,doc],env=env)
        pdf = folder / "main.pdf"
        if proc.returncode or not pdf.exists():
            # Some headless Linux sessions have no IPC for the Writer launcher.
            # Use LibreOfficeKit in a short-lived process with a private profile.
            subprocess.run([sys.executable, ROOT/"writer_export.py", doc, pdf], cwd=folder, env=env, check=True)
        data=pdf.read_bytes()
        if not data.startswith(b"%PDF") or b"%%EOF" not in data[-1024:]:
            raise ValueError("Incomplete PDF output")
        (ROOT/"main.pdf").write_bytes(data)


if __name__=="__main__":
    main()
