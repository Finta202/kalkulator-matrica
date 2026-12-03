import React, { useMemo, useState, useEffect, useRef } from "react";
import "./MatrixCalculator.css";

function createMatrix(r, c, fill = 0) {
  return Array.from({ length: r }, () => Array.from({ length: c }, () => fill));
}

function cloneMatrix(m) { 
  return m.map((row) => row.slice()); 
}

function isSquare(m) {
   return m.length > 0 && m.length === (m[0] ? m[0].length : 0); 
}

function shape(m) { 
  return [m.length, m[0] ? m[0].length : 0]; 
}

function add(A,B){
  const[ra,ca]=shape(A),[rb,cb]=shape(B); 
  if(ra!==rb||ca!==cb)throw new Error("Za zbrajanje matrice moraju biti iste dimenzije."); 
  const C=createMatrix(ra,ca); 
  for(let i=0;i<ra;i++)for(let j=0;j<ca;j++)C[i][j]=A[i][j]+B[i][j]; 
  return C;
}

function sub(A,B){
  const[ra,ca]=shape(A),[rb,cb]=shape(B); 
  if(ra!==rb||ca!==cb)throw new Error("Za oduzimanje matrice moraju biti iste dimenzije."); 
  const C=createMatrix(ra,ca); 
  for(let i=0;i<ra;i++)for(let j=0;j<ca;j++)C[i][j]=A[i][j]-B[i][j]; 
  return C;
}

function mul(A,B){
  const[ra,ca]=shape(A),[rb,cb]=shape(B); 
  if(ca!==rb)throw new Error("Broj stupaca A mora biti jednak broju redaka B."); 
  const C=createMatrix(ra,cb); 
  for(let i=0;i<ra;i++){
    for(let j=0;j<cb;j++){
      let s=0;
      for(let k=0;k<ca;k++)s+=A[i][k]*B[k][j]; 
      C[i][j]=s;
    }
  } 
  return C;
}

function transpose(A){
  const[r,c]=shape(A); 
  const T=createMatrix(c,r); 
  for(let i=0;i<r;i++){
    for(let j=0;j<c;j++){
      T[j][i]=A[i][j];
    }
  }   
  return T;
}

function determinant(A){
  if(!isSquare(A))throw new Error("Determinanta postoji samo za kvadratne matrice."); 
  const n=A.length, M=cloneMatrix(A); 
  let det=1,sign=1; 
  for(let i=0;i<n;i++){
    let pivot=i; 
    for(let r=i+1;r<n;r++) 
      if(Math.abs(M[r][i])>Math.abs(M[pivot][i])) pivot=r; 
    if(Math.abs(M[pivot][i])<1e-12) return 0; 
    if(pivot!==i){
      [M[i],M[pivot]]=[M[pivot],M[i]]; 
      sign*=-1;
    } 
    const piv=M[i][i]; 
    det*=piv; 
    for(let r=i+1;r<n;r++){
      const f=M[r][i]/piv; 
      for(let c=i;c<n;c++) M[r][c]-=f*M[i][c];
    }
  } 
  return det*sign;
}

function inverse(A) {
  if (!isSquare(A)) throw new Error("Inverz postoji samo za kvadratne matrice.");
  const n = A.length;

  // For 2x2 matrices, we can use the simple formula:
  if (n === 2) {
    const det = determinant(A);
    if (Math.abs(det) < 1e-12) throw new Error("Matrica je singularna (det=0), inverz ne postoji.");
    const inv = [
      [A[1][1] / det, -A[0][1] / det],
      [-A[1][0] / det, A[0][0] / det],
    ];
    return inv;
  }

  // For larger matrices (3x3 and above), we use Gaussian elimination
  const M = createMatrix(n, 2 * n);

  // Create augmented matrix [A | I]
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      M[i][j] = A[i][j];
      M[i][j + n] = (i === j) ? 1 : 0; // Identity matrix
    }
  }

  // Perform Gaussian elimination
  for (let i = 0; i < n; i++) {
    // Find the pivot row and swap it with the current row
    let pivot = i;
    for (let j = i + 1; j < n; j++) {
      if (Math.abs(M[j][i]) > Math.abs(M[pivot][i])) {
        pivot = j;
      }
    }

    // If pivot is zero, the matrix is singular
    if (Math.abs(M[pivot][i]) < 1e-12) {
      throw new Error("Matrica je singularna (det=0), inverz ne postoji.");
    }

    // Swap rows
    [M[i], M[pivot]] = [M[pivot], M[i]];

    // Scale the pivot row
    const pivotVal = M[i][i];
    for (let j = 0; j < 2 * n; j++) {
      M[i][j] /= pivotVal;
    }

    // Eliminate all other rows
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      const factor = M[j][i];
      for (let k = 0; k < 2 * n; k++) {
        M[j][k] -= factor * M[i][k];
      }
    }
  }

  // Extract the inverse matrix from the augmented matrix
  const Inv = createMatrix(n, n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      Inv[i][j] = M[i][j + n];
    }
  }

  return Inv;
}

function identity(n){
  const I=createMatrix(n,n); 
  for(let i=0;i<n;i++)I[i][i]=1; 
  return I;
}

function power(A,k){
  if(!Number.isInteger(k))throw new Error("Eksponent mora biti cijeli broj."); 
  if(!isSquare(A))throw new Error("Potenciranje je moguće samo za kvadratne matrice."); 
  const n=A.length; 
  if(k===0)return identity(n); 
  if(k<0)return power(inverse(A),-k); 
  let result=identity(n),base=cloneMatrix(A),e=k; 
  while(e>0){
    if(e&1)result=mul(result,base); 
    e>>=1; 
    if(e>0)base=mul(base,base);
  } 
  return result;
}

function scalarMul(A, k) {
  const [r, c] = shape(A);
  const R = createMatrix(r, c);
  for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) R[i][j] = A[i][j] * k;
  return R;
}

function nearlyZero(x,eps=1e-12){
  return Math.abs(x)<eps;
}

function fmt(x, dp) {
  if (nearlyZero(x)) x = 0;
  return Number(x).toFixed(dp);
}

function parseSafe(s){
  if(s.trim()==="")return 0; 
  const n=Number(s.replace(",",".")); 
  if(Number.isNaN(n))throw new Error("Neispravan broj u matrici."); 
  return n;
}

function toMatrix(values){
  return values.map((row)=>row.map(parseSafe));
}

function fromMatrix(m){
  return m.map((row)=>row.map((v)=>String(v)));
}

function MatrixEditor({ label, values, setValues, rows, cols, setRows, setCols, onDeterminant, onResult }) {
  const scrollerRef = useRef(null);
  useEffect(() => {
    const sc = scrollerRef.current;
    if (!sc) return;
    sc.scrollLeft = Math.max(0, (sc.scrollWidth - sc.clientWidth) / 2);
  }, [cols]);

  const updateSize = (r, c) => {
    const next = createMatrix(r, c, 0).map((row, i) => row.map((_, j) => (values[i] && values[i][j] !== undefined ? values[i][j] : "")));
    setValues(next); setRows(r); setCols(c);
  };
  const setCell = (i, j, val) => {
    const next = values.map((row) => row.slice());
    next[i][j] = val;
    setValues(next);
  };
  const colWidth = cols <= 5 ? "w-lg" : cols <= 8 ? "w-md" : cols <= 12 ? "w-sm" : cols <= 16 ? "w-xs" : "w-xxs";

  return (
    <div className="card text-center">
      <h2 className="h2">Matrica {label}</h2>

      <div className="row center gap">
        <span>redaka</span>
        <input type="number" className="num" min={1} max={10} value={rows}
            onChange={(e)=>updateSize(Math.min(10, Math.max(1, +e.target.value)), cols)} />
        <span>stupaca</span>
        <input type="number" className="num" min={1} max={10} value={cols}
            onChange={(e)=>updateSize(rows, Math.min(10, Math.max(1, +e.target.value)))} />
      </div>

      <div className="row center gap wrap">
        <button className="btn" onClick={() => setValues(createMatrix(rows, cols, 0).map(r=>r.map(() => "")))}>Clear</button>
        <button className="btn" onClick={() => setValues(createMatrix(rows, cols, 0).map(r=>r.map(() => "0")))}>All 0</button>
        <button className="btn" onClick={() => setValues(createMatrix(rows, cols, 1).map(r=>r.map(() => "1")))}>All 1</button>
        <button className="btn" onClick={() => 
          setValues(createMatrix(rows, cols, 0).map(r => 
            r.map(() => String(Math.floor(Math.random() * 19) - 9)))
          )}
        >
          Random (Whole Numbers)
        </button>

        <button
          className="btn"
          onClick={() =>
            setValues(
              createMatrix(rows, cols, 0).map((r) =>
                r.map(() => {
                  const num = Math.random() * 20 - 10;     // broj od -10 do 10
                  const decimals = Math.floor(Math.random() * 6); // slučajni broj decimala 0–5
                  return num.toFixed(decimals);
                })
              )
            )
          }
        >
          True Random
        </button>


        <button
            className="btn"
            onClick={() => {
              const transposed = transpose(toMatrix(values));
            setValues(fromMatrix(transposed));
            setRows(cols);   // zamjena dimenzija
            setCols(rows);
          }}
        >
          Transpose
        </button>

        <button 
            className="btn" 
            onClick={() => 
            onDeterminant(determinant(toMatrix(values)))
            }
            >Determinant
        </button>

        <button 
            className="btn" 
            onClick={() => 
            onResult(inverse(toMatrix(values)))
            }
            >Inverse
        </button>
      </div>

      <div ref={scrollerRef} className="scroller">
        <div className="inner">
          <table className="matrix">
            <tbody>
              {values.map((row, i) => (
                <tr key={i}>
                  {row.map((v, j) => (
                    <td key={j}>
                      <input
                        className={`cell ${colWidth}`}
                        value={v}
                        onChange={(e) => setCell(i, j, e.target.value)}
                      />
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <MatrixPower values={values} onResult={onResult} />
    </div>
  );
}

function MatrixPower({ values, onResult }) {
  const [exp, setExp] = useState("2");
  return (
    <div className="row center gap">
      <span>Power</span>
      <input className="num" value={exp} onChange={(e)=>setExp(e.target.value)} />
      <button className="btn" onClick={()=>onResult(power(toMatrix(values), Number(exp)))}>Apply</button>
    </div>
  );
}

function MatrixView({ m, dp = 4 }) {
  return (
    <div className="scroller">
      <div className="inner">
        <table className="matrix result">
          <tbody>
            {m.map((row, i) => (
              <tr key={i}>
                {row.map((v, j) => (
                  <td key={j}><div className="cell-read">{fmt(v, dp)}</div></td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export default function MatrixCalculator() {
  const [rowsA, setRowsA] = useState(2), [colsA, setColsA] = useState(2);
  const [rowsB, setRowsB] = useState(2), [colsB, setColsB] = useState(2);
  const [valsA, setValsA] = useState(createMatrix(rowsA, colsA).map(r=>r.map(()=>"" )));
  const [valsB, setValsB] = useState(createMatrix(rowsB, colsB).map(r=>r.map(()=>"" )));
  const [result, setResult] = useState(null);
  const [detVal, setDetVal] = useState(null);
  const [dp, setDp] = useState(4);
  const [kStr, setKStr] = useState("2");

  const A = useMemo(()=>toMatrix(valsA), [valsA]);
  const B = useMemo(()=>toMatrix(valsB), [valsB]);

  function handleBinary(op){
    setDetVal(null);
    try{
      const R = op==="add" ? add(A,B) : op==="sub" ? sub(A,B) : mul(A,B);
      setResult(R);
    }catch(e){ alert(e.message || String(e)); }
  }

  function copyResult(to){
    if(!result) return;
    const s = fromMatrix(result);
    if(to==="A"){ setRowsA(result.length); setColsA(result[0].length); setValsA(s); }
    else{ setRowsB(result.length); setColsB(result[0].length); setValsB(s); }
  }

  function handleScalar(target, mode = "mul") {
    setDetVal(null);
    try {
      const k = Number(kStr.replace(",", "."));
      if (Number.isNaN(k)) throw new Error("Skalar mora biti broj.");
      if (mode === "div") {
        if (k === 0) throw new Error("Dijeljenje skalarom 0 nije dopušteno.");
      }
      const M = target === "A" ? A : B;
      const factor = mode === "mul" ? k : (1 / k);
      const R = scalarMul(M, factor);
      setResult(R);
    } catch (e) {
      alert(e.message || String(e));
    }
  }

  function swapAB(){
    const rA=rowsA, cA=colsA, vA=valsA;
    setRowsA(rowsB); setColsA(colsB); setValsA(valsB);
    setRowsB(rA); setColsB(cA); setValsB(vA);
  }

  return (
    <div className="page">
      <div className="container">
        <h1 className="title">Matrix Calculator</h1>

        <div className="card">
          <div className="row center gap wrap btn-row">
            <button className="btn" onClick={()=>handleBinary("add")}>A + B</button>
            <button className="btn" onClick={()=>handleBinary("sub")}>A − B</button>
            <button className="btn" onClick={()=>handleBinary("mul")}>A × B</button>
            <button className="btn" onClick={swapAB}>A ↔ B</button>
            <div className="row center gap">
              <span>Rounding (dp)</span>
              <input type="number" className="num" min={0} max={10} value={dp}
                     onChange={(e)=>setDp(Math.min(10, Math.max(0, +e.target.value)))} />
            </div>
          </div>
        </div>
        <div className="row center gap wrap" style={{ marginTop: 12, marginBottom: 12 }}>
          <span>Scalar k</span>
          <input className="num" value={kStr} onChange={(e)=>setKStr(e.target.value)} />
          <button className="btn" onClick={()=>handleScalar("A","mul")}>k × A</button>
          <button className="btn" onClick={()=>handleScalar("B","mul")}>k × B</button>
          {/* Ako želiš i dijeljenje skalarom, ostavi i ova dva: */}
          <button className="btn" onClick={()=>handleScalar("A","div")}>A ÷ k</button>
          <button className="btn" onClick={()=>handleScalar("B","div")}>B ÷ k</button>
        </div>

        <div className="stack">
          <MatrixEditor label="A" values={valsA} setValues={setValsA}
                        rows={rowsA} cols={colsA} setRows={setRowsA} setCols={setColsA}
                        onDeterminant={(d)=>{ setResult(null); setDetVal(d); }}
                        onResult={(m)=>{ setDetVal(null); setResult(m); }} />

          <MatrixEditor label="B" values={valsB} setValues={setValsB}
                        rows={rowsB} cols={colsB} setRows={setRowsB} setCols={setColsB}
                        onDeterminant={(d)=>{ setResult(null); setDetVal(d); }}
                        onResult={(m)=>{ setDetVal(null); setResult(m); }} />
        </div>
        <div className="card text-center">
          <h3 className="h2">Rezultat</h3>

          {detVal !== null ? (
            <div className="note">
              Determinanta: <b>{fmt(detVal, dp)}</b>
            </div>
          ) : result ? (
            <>
              <MatrixView m={result} dp={dp} />
              <div className="row center gap">
                <button className="btn" onClick={() => copyResult("A")}>Kopiraj u A</button>
                <button className="btn" onClick={() => copyResult("B")}>Kopiraj u B</button>
              </div>
            </>
          ) : (
            <div className="muted">Nema rezultata još. Odaberi operaciju.</div>
          )}
        </div>
      </div>
    </div>
  );
}
