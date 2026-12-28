/* Print P [Pa], S and T of the liquidus, S and T of the solidus, and the heat capacity halfway
 * between both entropies, in SI units, at the pressures [Pa] listed in the file $PFILE.
 * Copy this file to the SPIDER folder and link it like the solver, without main.o:
 *   include Makefile
 *   curves: spider_curves.o $(filter-out main.o,$(SRC_O))
 *           $(CLINKER) -o $@ $^ $(PETSC_TS_LIB)
 * Run it with the options that PROTEUS passes to SPIDER for the melting curve. */
#include "parameters.h"
#include "eos_composite.h"
int main(int argc, char **argv){
    Parameters P; EOS *ph; PetscInt n; double p; FILE *f;
    PetscCall(PetscInitialize(&argc,&argv,NULL,NULL));
    PetscCall(ParametersCreate(&P));
    PetscCall(EOSCompositeGetSubEOS(P->eos,&ph,&n));
    ScalingConstants s=P->scaling_constants; f=fopen(getenv("PFILE"),"r");
    while(fscanf(f,"%lf",&p)==1){
        PetscScalar B[2]; EOSEvalData e[2],m;
        for(int k=0;k<2;k++){ PetscCall(EOSGetPhaseBoundary(ph[k],p/s->PRESSURE,&B[k],NULL)); PetscCall(EOSEval(ph[k],p/s->PRESSURE,B[k],&e[k])); }
        PetscCall(EOSEval(P->eos,p/s->PRESSURE,0.5*(B[0]+B[1]),&m));
        printf("!ref %.17g %.10g %.10g %.10g %.10g %.10g\n",p,B[0]*s->ENTROPY,e[0].T*s->TEMP,B[1]*s->ENTROPY,e[1].T*s->TEMP,m.Cp*s->ENTROPY);
    }
    PetscCall(PetscFinalize()); return 0;
}
