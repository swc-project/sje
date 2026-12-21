const o = { d(v) { 'use strict'; console.log(this === o, this === undefined, typeof this); } };
@(o.d) class A {}
@o.d class B {}
