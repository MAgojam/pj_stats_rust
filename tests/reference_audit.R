# Independent references from base R, not from the Rust implementation.
args <- commandArgs(TRUE)
out <- args[1]
grid <- expand.grid(x=c(-10,-2,0,.5,3,10,40), df=c(.5,1,2,5,30,1e6), ncp=c(-10,-2,0,2,10,40))
tref <- lapply(seq_len(nrow(grid)),function(i) {z<-grid[i,]; c(as.list(z),list(value=suppressWarnings(pt(z$x,z$df,ncp=z$ncp))))})
grid <- expand.grid(x=c(0,.01,.5,2,10,100,1e4),df1=c(.5,1,5,30),df2=c(1,5,40),ncp=c(0,.1,2,20,1000))
fref <- lapply(seq_len(nrow(grid)),function(i) {z<-grid[i,]; c(as.list(z),list(value=pf(z$x,z$df1,z$df2,ncp=z$ncp)))})
tables <- list(matrix(c(1,9,11,3),2,byrow=TRUE),matrix(c(0,1e12,7,1e12),2,byrow=TRUE),
               matrix(c(3,1e12,20,2e12),2,byrow=TRUE),matrix(c(10,20,30,40),2,byrow=TRUE))
fisher <- lapply(tables,function(x) {
  if(max(x)<=.Machine$integer.max) {r<-fisher.test(x);p<-r$p.value;odds<-unname(r$estimate)} else {
    m<-sum(x[,1]);n<-sum(x[,2]);k<-sum(x[1,]);s<-seq(max(0,k-n),min(k,m))
    mass<-dhyper(s,m,n,k);p<-sum(mass[mass<=dhyper(x[1,1],m,n,k)*(1+1e-7)]);odds<-NA_real_
  }
  list(table=unname(split(x,row(x))),p=p,or=odds)
})
groups <- list(list(a=c(.1,.3,1.2,2.5,3.7),b=c(.2,.8,1.4,2.8,4,5)),
               list(a=c(10,11,15,18),b=c(4,5,7,12,15)),list(a=c(1,2),b=c(2,4,7)))
effects <- lapply(groups,function(g) {
  n1<-length(g$a);n2<-length(g$b);df<-n1+n2-2
  sp<-sqrt(((n1-1)*var(g$a)+(n2-1)*var(g$b))/df)
  d<-(mean(g$a)-mean(g$b))/sp;c<-sqrt(n1*n2/(n1+n2));j<-exp(lgamma(df/2)-lgamma((df-1)/2))/sqrt(df/2)
  ci<-vapply(c(.975,.025),function(p)uniroot(function(ncp)suppressWarnings(pt(d*c,df,ncp=ncp))-p,c(-100,100),tol=1e-12)$root/c,numeric(1))
  list(a=g$a,b=g$b,d=d,g=j*d,ci=j*ci)
})
set.seed(428)
shapiro <- lapply(c(5,8,20,50,100),function(n) {
  x<-rnorm(n)^3;r<-shapiro.test(x);list(x=x,w=unname(r$statistic),p=r$p.value)
})
regression <- lapply(c(12,40,100),function(n) {
  x1<-sin(seq_len(n)*.37);x2<-cos(seq_len(n)*.23)
  y<-.4+2.3*x1-.7*x2+sin(seq_len(n)*.91)*.2
  fit<-lm(y~x1+x2);X<-model.matrix(fit);B<-solve(crossprod(X));h<-hatvalues(fit)
  V<-B%*%crossprod(X,X*(residuals(fit)/(1-h))^2)%*%B
  list(x=list(x1,x2),y=y,beta=unname(coef(fit)),se=unname(coef(summary(fit))[,2]),
       hc3=unname(sqrt(diag(V))),rss=deviance(fit),hat=unname(h))
})
jsonlite::write_json(list(t=tref,f=fref,fisher=fisher,effects=effects,shapiro=shapiro,regression=regression,reference=R.version.string),out,auto_unbox=TRUE,digits=NA)
cat('Base R reference: ',length(tref),' t; ',length(fref),' F; ',length(fisher),' Fisher; ',length(effects),' effect CIs\n',sep='')
