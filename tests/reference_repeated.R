# Independent base R repeated-measures references. jsonlite is only serialization.
library(jsonlite)
args<-commandArgs(TRUE);stopifnot(length(args)==1L)
set.seed(7312026)
cases<-list()
for(model in c('rm_anova','rm_ancova','rm_manova','rm_mancova')) {
 for(with_group in c(FALSE,TRUE)) for(nt in c(2L,3L,4L)) {
  n<-if(with_group)48L else 32L
  groups<-if(with_group)rep(c('A','B','C'),c(13L,17L,18L))else NULL
  gcode<-if(with_group)match(groups,c('A','B','C'))-1 else rep(0,n)
  cv<-if(grepl('ancova',model))list(age=rnorm(n)+gcode*.5,baseline=rnorm(n))else list()
  o<-if(grepl('manova|mancova',model))2L else 1L
  ys<-lapply(seq_len(o),function(j){
    subject<-rnorm(n);noise<-matrix(rnorm(n*nt),n,nt)
    noise[,nt]<-noise[,nt]*2.7
    y<-noise+subject%o%rep(1,nt)+gcode%o%seq(.1,1,length.out=nt)
    if(length(cv))y<-y+cv$age%o%seq(.1,.7,length.out=nt)+cv$baseline%o%rep(.3,nt)
    y+matrix(rep(seq(0,.6*j,length.out=nt),each=n),n,nt)
  });names(ys)<-if(o==1)'Outcome'else c('Mood','Pain')
  # Preserve raw positions; listwise exclusion must be shared by every outcome.
  ys[[1]][3,2]<-NA
  if(length(cv))cv$age[5]<-NA
  if(with_group)groups[7]<-NA
  ok<-Reduce('&',lapply(ys,function(y)apply(is.finite(y),1,all)))
  if(length(cv))ok<-ok&Reduce('&',lapply(cv,is.finite))
  if(with_group)ok<-ok&!is.na(groups)
  yclean<-lapply(ys,function(y)y[ok,,drop=FALSE]);nn<-sum(ok)
  refs<-lapply(cv,function(x)mean(x[ok])); X<-matrix(1,nn,1);colnames(X)<-'Intercept'
  terms<-list(Time=1L)
  if(with_group){gg<-factor(groups[ok],levels=c('A','B','C'));gc<-contr.sum(3)[as.integer(gg),,drop=FALSE];start<-ncol(X)+1L;X<-cbind(X,gc);terms$Group<-start:ncol(X)}
  if(length(cv))for(name in sort(names(cv))){
    terms[[paste0('Covariate:',name)]]<-ncol(X)+1L
    value<-cv[[name]][ok]-refs[[name]]
    X<-cbind(X,value/max(abs(value)))
  }
  C<-qr.Q(qr(contr.helmert(nt))); C0<-matrix(1/sqrt(nt),nt,1)
  uni<-list();mv<-list();sph<-list()
  fit <- function(Y,removed=integer()){
    xx<-if(length(removed))X[,-removed,drop=FALSE]else X
    model<-if(ncol(xx))lm(Y~xx-1)else lm(Y~0)
    class(model)<-c('mlm','lm')
    for(field in c('coefficients','residuals','effects','fitted.values'))model[[field]]<-if(is.null(model[[field]]))matrix(numeric(),0,ncol(as.matrix(Y)))else as.matrix(model[[field]])
    model
  }
  scalar_test<-function(z,removed){
    xx<-X;full<-lm(z~xx-1);xx<-X[,-removed,drop=FALSE];red<-if(ncol(xx))lm(z~xx-1)else lm(z~0)
    result<-anova(red,full);value<-result$F[2];p<-result$'Pr(>F)'[2]
    data.frame(F=value,`num Df`=length(removed),`den Df`=df.residual(full),`Pr(>F)`=p,`G-G Pr`=p,`H-F Pr`=p,check.names=FALSE)
  }
  for(name in names(yclean)){
    y<-yclean[[name]]; f<-fit(y)
    ss<-stats:::sphericity(SSD(f),T=t(C))
    mw<-if(nt>2)mauchly.test(f,T=t(C))else NULL
    sph[[name]]<-list(epsilon_GG=ss$GG.eps,epsilon_HF=min(1,ss$HF.eps),W=if(is.null(mw))NULL else unname(mw$statistic),p=if(is.null(mw))NULL else mw$p.value)
    for(term in names(terms)){
      red<-fit(y,terms[[term]])
      test<-if(nt==2)rbind(NA,scalar_test(as.vector(y%*%C),terms[[term]]))else anova(f,red,test='Spherical',T=t(C))
      effect<-if(term=='Time')'Time'else paste0('Time:',term)
      row<-as.list(test[2,c('F','num Df','den Df','Pr(>F)','G-G Pr','H-F Pr')]);names(row)<-c('F','df1','df2','p_value','p_GG','p_HF')
      row$Outcome<-name;row$Effect<-effect;row$Stratum<-'within';uni[[length(uni)+1]]<-row
      if(term!='Time'){
        test<-rbind(NA,scalar_test(as.vector(y%*%C0),terms[[term]]))
        row<-as.list(test[2,c('F','num Df','den Df','Pr(>F)')]);names(row)<-c('F','df1','df2','p_value')
        row$Outcome<-name;row$Effect<-term;row$Stratum<-'between';uni[[length(uni)+1]]<-row
      }
    }
  }
  joint<-do.call(cbind,lapply(yclean,function(y)y%*%C));average<-do.call(cbind,lapply(yclean,function(y)y%*%C0))
  for(stratum in c('within','between')){
    Y<-if(stratum=='within')joint else average
    for(term in names(terms)){
      if(stratum=='between'&&term=='Time')next
      f<-fit(Y);red<-fit(Y,terms[[term]])
      for(stat in c('Pillai','Wilks','Hotelling-Lawley')){
        if(ncol(Y)==1){
          scalar<-scalar_test(as.vector(Y),terms[[term]]);ratio<-scalar$F*scalar$'num Df'/scalar$'den Df'
          value<-switch(stat,Pillai=ratio/(1+ratio),Wilks=1/(1+ratio),`Hotelling-Lawley`=ratio)
          test<-data.frame(value=value,`approx F`=scalar$F,`num Df`=scalar$'num Df',`den Df`=scalar$'den Df',`Pr(>F)`=scalar$'Pr(>F)',check.names=FALSE)
          names(test)[1]<-stat;test<-rbind(NA,test)
        }else test<-anova(f,red,test=stat)
        row<-as.list(test[2,c(stat,'approx F','num Df','den Df','Pr(>F)')]);names(row)<-c('Value','F','df1','df2','p_value')
        row$Effect<-if(stratum=='within'&&term!='Time')paste0('Time:',term)else term;row$Stratum<-stratum;row$Statistic<-stat
        mv[[length(mv)+1]]<-row
      }
    }
  }
  cases[[length(cases)+1]]<-list(model=model,misure=lapply(ys,function(y)lapply(seq_len(nt),function(j)y[,j])),gruppi=groups,covariate=cv,
      included_rows=which(ok)-1L,n_subjects=nn,refs=refs,univariate=uni,sphericity=sph,multivariate=mv)
 }
}
write_json(list(R_version=R.version.string,cases=cases),args[1],digits=17,auto_unbox=TRUE,na='null',null='null',pretty=TRUE)
