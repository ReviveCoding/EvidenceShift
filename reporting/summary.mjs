import fs from 'node:fs';
import {Workbook,SpreadsheetFile} from '@oai/artifact-tool';
import {fileURLToPath} from 'node:url';
import path from 'node:path';
const data=JSON.parse(fs.readFileSync(path.join(path.dirname(fileURLToPath(import.meta.url)),'tables.json'),'utf8'));
const book=Workbook.create();
function col(i){let out='';for(i++;i;i=Math.floor((i-1)/26))out=String.fromCharCode(65+(i-1)%26)+out;return out;}
for(const [i,[name,{columns,rows}]] of Object.entries(data).entries()){
 const s=book.worksheets.add(name);s.showGridLines=false;
 const h=rows.length+1,w=columns.length,full=s.getRangeByIndexes(0,0,h,w);
 full.values=[columns,...rows];full.format.font={name:'Malgun Gothic',size:10,color:'#173744'};
 const table=s.tables.add('A1:'+col(w-1)+h,true,'Study'+i);table.style='TableStyleMedium2';table.showBandedRows=true;
 const hdr=s.getRangeByIndexes(0,0,1,w);hdr.format.fill='#155B64';hdr.format.font={name:'Malgun Gothic',bold:true,size:10,color:'#FFFFFF'};hdr.format.rowHeightPx=40;hdr.format.wrapText=true;s.freezePanes.freezeRows(1);
 columns.forEach((c,j)=>{const band=s.getRangeByIndexes(1,j,h-1,1);const sample=rows.slice(0,220).map(r=>r[j]).filter(v=>typeof v==='string');const length=t=>[...String(t)].reduce((a,c)=>a+(c.charCodeAt(0)>255?1.65:1),0);const width=Math.max(82,Math.min(name==='안내'||name==='38개 실험'?465:270,Math.max(length(c),...sample.map(length),8)*7.7+24));band.format.columnWidthPx=width;
 const ns=rows.map(r=>r[j]).filter(x=>typeof x==='number');if(ns.length&&ns.some(v=>!Number.isInteger(v)))band.setNumberFormat('0.0000');});
 if(name==='안내'||name==='38개 실험'){full.format.wrapText=true;s.getRangeByIndexes(1,0,h-1,w).format.rowHeightPx=45;}
}
const p=await SpreadsheetFile.exportXlsx(book);await p.save(process.argv[2]);
