# Independent numerical oracle. Run explicitly to regenerate fixtures with base R.
args <- commandArgs(TRUE)
if(length(args)!=1L) stop('Specify output JSON path')
suppressPackageStartupMessages(library(jsonlite))
set.seed(20261116)
records <- lapply(c(2L,3L), function(k) {
  n <- 24L*k
  g <- rep(LETTERS[seq_len(k)], each=24L)
  cov <- rnorm(n)+rep(seq_len(k),each=24L)*0.8
  y <- 1.7*cov+rep(seq_len(k),each=24L)*0.6+rnorm(n)
  z <- matrix(rnorm(n*3),n,3)
  Y <- cbind(y, .4*y+z[,1], -.2*cov+z[,2]+rep(seq_len(k),each=24L))
  colnames(Y)<-c('y','z','w')
  tests<-c('Pillai','Wilks','Hotelling-Lawley')
  mv<-function(fit,term) lapply(tests,function(test) unname(summary(fit,test=test)$stats[term,2:6]))
  full <- lm(y~g+cov)
  list(y=y,x=cov,g=g,Y=as.list(as.data.frame(Y)),
    desc=list(mean=mean(y),sd=sd(y),var=var(y),median=median(y),q=quantile(y,c(.25,.5,.75),names=FALSE),ci=as.numeric(t.test(y)$conf.int)),
    pearson=list(r=unname(cor.test(y,cov)$estimate),p=cor.test(y,cov)$p.value,ci=as.numeric(cor.test(y,cov)$conf.int)),
    spearman=list(r=unname(cor.test(y,cov,method='spearman')$estimate),p=cor.test(y,cov,method='spearman',exact=FALSE)$p.value),
    independent=lapply(c(FALSE,TRUE),function(equal) {
      a<-y[g=='A'];b<-y[g=='B'];t<-t.test(a,b,var.equal=equal)
      list(t=unname(t$statistic),df=unname(t$parameter),p=t$p.value,ci=as.numeric(t$conf.int))
    }),
    paired={t<-t.test(y,cov,paired=TRUE);list(t=unname(t$statistic),p=t$p.value,ci=as.numeric(t$conf.int))},
    one=list(t=unname(t.test(y,mu=.4)$statistic),p=t.test(y,mu=.4)$p.value),
    welch=unname(c(oneway.test(y~g)$statistic,oneway.test(y~g)$parameter,oneway.test(y~g)$p.value)),
    anova=unname(unlist(summary(aov(y~g))[[1]][1,c('F value','Pr(>F)')])),
    kruskal=unname(c(kruskal.test(y~g)$statistic,kruskal.test(y~g)$p.value)),
    ancova=unname(as.matrix(drop1(full,test='F')[c('g','cov'),c('F value','Pr(>F)')])),
    manova=mv(manova(Y~g),'g'),mancova=mv(manova(Y~cov+g),'g'),
    ols=list(b=unname(coef(lm(y~cov))),se=unname(coef(summary(lm(y~cov)))[,2]),p=unname(coef(summary(lm(y~cov)))[,4]),r2=summary(lm(y~cov))$r.squared))
})
p<-c(.001,.01,.03,.04,.15,1,NA,.01)
adjust<-lapply(c('holm','bonferroni','BH','BY','none'),function(m) p.adjust(p,m))
names(adjust)<-c('holm','bonferroni','BH','BY','none')
counts<-matrix(c(10,20,30,15,15,20),nrow=2,byrow=TRUE)
ct<-suppressWarnings(chisq.test(counts,correct=FALSE))
# CDF/quantile fixtures exercise small df and tails where the original implementation failed.
grid<-expand.grid(df=c(1,2,3,5,10,100,1000),p=c(.0001,.025,.5,.975,.9999))
grid$q<-qt(grid$p,grid$df)
grid$t_p<-2*pt(-abs(grid$q),grid$df)
fg<-expand.grid(f=c(0,.1,1,10,1000),df1=c(1,2,7,100),df2=c(1,5,70,1000));fg$p<-pf(fg$f,fg$df1,fg$df2,lower.tail=FALSE)
cg<-expand.grid(chi2=c(0,.1,1,10,100,1000),df=c(.1,1,2,10,100,1000));cg$p<-pchisq(cg$chi2,cg$df,lower.tail=FALSE)
result<-list(R_version=R.version.string,records=records,p_values=p,adjust=adjust,
  counts=list(table=unname(counts),chi2=unname(ct$statistic),p=ct$p.value,expected=unname(ct$expected)),
  mann=list(x=c(1,1,2,3,5,7),y=c(2,2,4,6,8,9),p=wilcox.test(c(1,1,2,3,5,7),c(2,2,4,6,8,9),exact=FALSE,correct=TRUE)$p.value),
  distributions=grid,fisher=fg,chi_squared=cg)
write_json(result,args[1],digits=17,pretty=TRUE,auto_unbox=TRUE,na='null')
