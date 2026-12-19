import { format } from 'prettier/standalone'
import * as babel from 'prettier/plugins/babel'
import * as estree from 'prettier/plugins/estree'

format('const f=x=>({n:x+1})', { parser: 'babel', plugins: [babel, estree], semi: false })
  .then((code) => console.log(JSON.stringify(code)))
