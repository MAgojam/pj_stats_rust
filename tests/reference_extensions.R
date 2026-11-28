# Independent base R 4.x references; no native library is called here.
args<-commandArgs(TRUE)
out<-if(length(args))args[1] else 'tests/reference_extensions.json'
set.seed(281126)
rangeCases<-expand.grid(q=c(.5,2,4,7,12),k=c(2,3,8,30,100),df=c(2,5,30,1000,Inf))
ranges<-lapply(seq_len(nrow(rangeCases)),function(i){z<-rangeCases[i,];list(q=z$q,k=z$k,df=if(is.infinite(z$df))'inf' else z$df,p=ptukey(z$q,z$k,z$df))})
quantiles<-lapply(list(c(.5,3,5),c(.95,3,12),c(.99,8,30),c(.95,30,1000),c(.95,100,Inf)),function(z)
  list(p=z[1],k=z[2],df=if(is.infinite(z[3]))'inf' else z[3],q=qtukey(z[1],z[2],z[3])))
groups<-list(c(1.2,2,3.1,4.5,5),c(3,3.4,4,5.5,6.1,7),c(1,2,4,8,11,14,15),c(-1,.5,1,2))
g<-factor(rep(seq_along(groups),lengths(groups))); y<-unlist(groups)
fit<-aov(y~g);tukey<-TukeyHSD(fit)$g
pairs<-combn(seq_along(groups),2,simplify=FALSE)
posthoc<-lapply(pairs,function(ij){
 i<-ij[1];j<-ij[2];ni<-length(groups[[i]]);nj<-length(groups[[j]])
 ai<-var(groups[[i]])/ni;aj<-var(groups[[j]])/nj;se<-sqrt(ai+aj)
 df<-(ai+aj)^2/(ai^2/(ni-1)+aj^2/(nj-1));d<-mean(groups[[i]])-mean(groups[[j]])
 q<-abs(d)*sqrt(2)/se; margin<-qtukey(.95,length(groups),df)*se/sqrt(2)
 # R TukeyHSD uses the reverse difference; invert its confidence limits.
 tk<-tukey[paste(j,i,sep='-'),]
 list(i=i,j=j,gh=list(diff=d,se=se,df=df,p=ptukey(q,length(groups),df,lower.tail=FALSE),ci=c(d-margin,d+margin)),
      tukey=list(diff=-unname(tk['diff']),p=unname(tk['p adj']),ci=c(-unname(tk['upr']),-unname(tk['lwr']))))
})
powers<-list()
for(kind in c('two.sample','one.sample','paired'))for(n in c(3,12,40,150))for(d in c(0,.2,.7,1.5)){
 z<-power.t.test(n=n,delta=d,sd=1,type=kind,strict=TRUE)
 powers[[length(powers)+1]]<-list(n=n,d=d,kind=switch(kind,two.sample='indipendenti',one.sample='singolo',paired='appaiato'),p=z$power)
}
anova<-lapply(list(c(3,10,.2),c(4,25,.3),c(6,40,.5),c(3,5,0)),function(z)
 list(k=z[1],n=z[2],f=z[3],p=pf(qf(.95,z[1]-1,z[1]*(z[2]-1)),z[1]-1,z[1]*(z[2]-1),ncp=z[1]*z[2]*z[3]^2,lower.tail=FALSE)))
cols<-list(a=c(1,4,3,7,2,NA,8,9,5,10),b=c(8,9,11,7,6,12,4,3,5,2),constant=rep(1,10),too_few=c(1,rep(NA,9)))
groupsBatch<-c(rep('A',5),rep('B',5))
batch<-lapply(c(FALSE,TRUE),function(pooled){
 tests<-lapply(cols[1:2],function(x)t.test(x[groupsBatch=='A'],x[groupsBatch=='B'],var.equal=pooled))
 adj<-p.adjust(vapply(tests,function(t)t$p.value,numeric(1)),method='holm')
 list(pooled=pooled,rows=lapply(seq_along(tests),function(i){t<-tests[[i]];list(name=names(tests)[i],t=unname(t$statistic),df=unname(t$parameter),p=t$p.value,adjusted=adj[i],ci=unname(t$conf.int))}))
})
extra<-lapply(c(1,2,5,6,10,30,100,2000),function(n){
 x<-round(rnorm(n),1);s<-sort(x);trim<-.2;h<-floor(n*trim);w<-pmin(pmax(x,s[h+1]),s[n-h]);ranks<-seq_len(ceiling(n/2))
 tails<-pbinom(ranks-1,n,.5);valid<-which(2*tails<=.05)
 r<-if(length(valid))max(valid) else 0L
 list(x=x,trimmed=mean(x,trim=trim),winsor=mean(w),median=median(x),rank=r,coverage=if(r)1-2*pbinom(r-1,n,.5) else 1,
      ci=if(r)unname(c(s[r],s[n-r+1])) else NULL)
})
legacy<-lapply(list(list(a=c(1,1,2,4,4),b=c(1,3,3,5,6)),list(a=c(2,5,9),b=c(1,3,4,7)),list(a=c(1,2,3,4),b=c(1,2,4,3))),function(z){
 w<-wilcox.test(z$a,z$b,exact=FALSE,correct=TRUE)
 list(a=z$a,b=z$b,mann_p=w$p.value,mann_u=unname(w$statistic))
})
spearman<-lapply(list(list(x=c(1,1,3,4,5,5),y=c(2,3,3,7,6,8)),list(x=c(1,2,3,4),y=c(1,2,4,3))),function(z){
 ct<-cor.test(z$x,z$y,method='spearman',exact=FALSE)
 list(x=z$x,y=z$y,r=unname(ct$estimate),p=ct$p.value)
})
jsonlite::write_json(list(reference=R.version.string,ranges=ranges,quantiles=quantiles,groups=groups,posthoc=posthoc,
 powers=powers,anova=anova,columns=cols,groups_batch=groupsBatch,batch=batch,extra=extra,legacy=legacy,spearman=spearman),out,auto_unbox=TRUE,digits=NA,na='null',null='null')
cat('Extension references generated:',length(ranges),'range CDFs;',length(quantiles),'quantiles;',length(powers),'powers\n')
