# Bundled physics sources

The phase-space, PDF and running-coupling code was copied from
`../mcmc/ula_stein_evt_gen/ula_stein_evt_gen/cross_section`. Its MIT notice is
in `SOURCE_LICENSE.txt`. This does not relicense the generated code or data.

- `v_jets/model/` and `v_jets/processes/`: MadGraph5_aMC@NLO 3.6.2 generated
  Standard Model code, converted to JAX with MadJax (Apache-2.0). Sources:
  https://github.com/mg5amcnlo/mg5amcnlo and https://github.com/madjax-hep/madjax.
  The retained process routines are u ubar -> Z + 0..5 gluons; unused W
  routines were removed. Generated-file attribution and the MadGraph notice
  below are retained. MadJax license: https://www.apache.org/licenses/LICENSE-2.0.
- `lhapdf/`: central NNPDF40_lo_as_01180 grid (DataVersion 1, set 331900),
  from https://lhapdfsets.web.cern.ch/current/. Numerical contents are
  unchanged. The bundled `.info` file identifies its authors and reference
  (NNPDF Collaboration, arXiv:2109.02653). It is not covered by the MIT notice.
- The phase-space map follows the Chili algorithm (arXiv:2302.10449); no
  Chili source code is redistributed.

`SOURCE_MANIFEST.json` records the original source and current file hashes.

## MadGraph5_aMC@NLO license notice

The MadGraph5_aMC@NLO software comes with the following Open Source License,
adapted from the University of Illinois/NCSA license.

Copyright (c) 2009, 2013, the MadTeam. All rights reserved.

Developed by the "MadTeam", i.e. Johan Alwall, Rikkert Frederix, Stefano
Frixione, Michel Herquet, Valentin Hirschi, Fabio Maltoni, Olivier Mattelaer,
Tim Stelzer, Paolo Torrielli, and Marco Zaro.

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal with
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimers.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimers in the documentation
   and/or other materials provided with the distribution.
3. Neither the name "MadTeam", the names of the authors, their institution, nor
   the names of its contributors may be used to endorse or promote products
   derived from this Software without specific prior written permission.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH
THE SOFTWARE.
