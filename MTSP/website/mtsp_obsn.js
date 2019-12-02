$(document).ready(function() {
    var url = new URL(window.location);
    var params = new URLSearchParams(url.search);
    psr=params.get("psr")
    utc=params.get("utc");
    freq=params.get("freq");
    if (psr===null || utc==null || freq==null) {
        loadmenu();
    } else {
        psr = psr.replace(" ","+");
        loadpsr(psr,utc,freq);
    }
});

var root;
var imgsize;

var img_types = {
'I':       {'name': 'Stokes I', 'have':false, 'zoomable':true, 'section': 'block'},
'Q':       {'name': 'Stokes Q', 'have':false, 'zoomable':true, 'section': 'block'},
'U':       {'name': 'Stokes U', 'have':false, 'zoomable':true, 'section': 'block'},
'V':       {'name': 'Stokes V', 'have':false, 'zoomable':true, 'section': 'block'},
'pa':      {'name': 'PA',       'have':false, 'zoomable':true, 'section': 'block'},
'Lfrac':   {'name': '%linear',  'have':false, 'zoomable':true, 'section': 'block'},
'Cfrac':   {'name': '%circular','have':false, 'zoomable':true, 'section': 'block'},
'Fstack_I':{'name': 'Stokes I','have':false, 'zoomable':true, 'section': 'fstack'},
'Fstack_Q':{'name': 'Stokes Q','have':false, 'zoomable':true, 'section': 'fstack'},
'Fstack_U':{'name': 'Stokes U','have':false, 'zoomable':true, 'section': 'fstack'},
'Fstack_V':{'name': 'Stokes V','have':false, 'zoomable':true, 'section': 'fstack'},
'I_hist':  {'name': 'I Hist.','have':false, 'zoomable':false, 'section': 'sum'},
'pa_hist': {'name': 'PA Hist.','have':false, 'zoomable':false, 'section': 'sum'},
'autocorr':{'name': 'AutoCorr','have':false, 'zoomable':false, 'section': 'sum'},
};


function loadmenu_obs(psrname, obsn, tgt) {
    li=$("<li></li>");
    li.on('click', function() {
        window.location.href="?psr="+psrname+"&utc="+obsn['utc']+"&freq="+obsn['bandname'];
    });
    var img3 = $('<img src='+obsn['firstplot']+'>');
    var img0 = $('<img src='+obsn['histplot']+'>');
    var img1 = $('<img src='+obsn['paplot']+'>');
    var img2 = $('<img src='+obsn['corplot']+'>');
    img0.addClass('tiny');
    img1.addClass('tiny');
    img2.addClass('tiny');
    img3.addClass('tiny');
    img0.hide()
    img1.hide()
    img2.hide()
    img3.hide()
    img0.on('load', function() {$(this).show();})
    img1.on('load', function() {$(this).show();})
    img2.on('load', function() {$(this).show();})
    img3.on('load', function() {$(this).show();})
    img0.appendTo(li);
    img1.appendTo(li);
    img2.appendTo(li);
    img3.appendTo(li);
    li.appendTo(tgt);
}

function loadmenu() {
    window.document.title="MTSP: Menu";
    $('#pageroot').load("menu.html",function(data,ts,jq) {
        $.get("menu.json", function(data,ts,jq){
            var pulsars=data['pulsars'];
            var obsn=data['obs'];
            var psrlist=$('#psrlist');
            for(i in pulsars) {
                var psrname=pulsars[i]['name'];
                var li = $("<li>"+psrname+"</li>");

                var list=$("<ul></ul>");
                list.addClass("obslist");
                for (j in obsn[psrname]) {
                    loadmenu_obs(psrname,obsn[psrname][j],list);
                }
                list.appendTo(li);
                li.appendTo(psrlist);
            }
        });
    });
}

function setup_radio() {
  imgsize=Cookies.get('imgsize');
  if (imgsize===undefined){
    imgsize='small';
  }
  $("input[name=imgsize]").removeAttr('checked');
  $("input[name=imgsize][value="+imgsize+"]").prop('checked',true);

  $("input[name=imgsize]").on('change', function() {
    imgsize=this.value;
    set_plot_size();
  });
  set_plot_size();
  $('img').show();




}

function set_plot_size() {
  $('#plots img').removeClass('normal');
  $('#plots img').removeClass('tiny');
  $('#plots img').removeClass('small');
  $('#plots img').addClass(imgsize);
}

function loadpsr(psr, utc, freq) {
    root = psr+"/"+utc+"/"+freq+"/plots/";
    jsonpath=root+"pipeline_info.json";
    $('#pageroot').load("psr.html",function(data,ts,jq) {
        window.document.title="MTSP: "+psr;
        $('#jsonpath').html(jsonpath);
        $.get(jsonpath,loadjson);
    });
}

function loadjson(data, textStatus, jqXHR ) {
    var str = JSON.stringify(data, null, 2)
    $('#content').hide();
    $('#rawjson').html(str);

    $('#psr').html(data['input_data']['psr']['name'])
    $('#utc').html(data['input_data']['utc'])

    var blocks=[]
    var plots=data['output_data']['plots']['zoom'];
    for (ktype in plots) {
        type=plots[ktype];
        if (ktype in img_types){
          for (kplot in type) {
              plot=type[kplot];
              var img = $('<img>');
              img.attr('src',root+plot);
              img.addClass(ktype);
              img.addClass('zoom')
              img.hide();
              img_types[ktype]['have']=true;
              if (img_types[ktype]['section']=='block'){
                while(blocks.length <= kplot){
                  blocks.push($("<div class='pulseblock'></div>"));
                }
                blocks[kplot].append(img);
              } else {
                $('div#'+img_types[ktype]['section']).append(img);
              }
            }
        }
    }
    plots=data['output_data']['plots']['full'];
    for (ktype in plots) {
        type=plots[ktype];
        if (ktype in img_types){
          for (kplot in type) {
              plot=type[kplot];
              var img = $('<img>');
              img.attr('src',root+plot);
              img.addClass(ktype);
              img.addClass('full')
              img.hide();
              img_types[ktype]['have']=true;
              if (img_types[ktype]['section']=='block'){
                while(blocks.length <= kplot){
                  blocks.push($("<div class='pulseblock'></div>"));
                }
                blocks[kplot].append(img);
              } else {
                $('div#'+img_types[ktype]['section']).append(img);
              }
          }
        }
    }
    plots=data['output_data']['plots']['other'];
    for (ktype in plots) {
        type=plots[ktype];
        if (ktype in img_types){
          for (kplot in type) {
              plot=type[kplot];
              var img = $('<img>');
              img.attr('src',root+plot);
              img.addClass(ktype);
              img.addClass('other')
              img.hide();
              img_types[ktype]['have']=true;
              if (img_types[ktype]['section']=='block'){
                while(blocks.length <= kplot){
                  blocks.push($("<div class='pulseblock'></div>"));
                }
                blocks[kplot].append(img);
              } else {
                $('div#'+img_types[ktype]['section']).append(img);
              }
          }
        }
    }
    for (b in blocks){
      $('div#block').append(blocks[b]);
    }
    setup_radio();
    $('#content').show();
}

function make_plnfo_table(data) {
    var tbl_head = document.createElement("thead");

    var row = tbl_head.insertRow();
    var cell = row.insertCell();
    cell.appendChild(document.createTextNode(""));
    var cell = row.insertCell();
    cell.appendChild(document.createTextNode("Fold"));
    var cell = row.insertCell();
    cell.appendChild(document.createTextNode("Single"));
    var cell = row.insertCell();
    cell.appendChild(document.createTextNode("Plots"));

    var tbl_body = document.createElement("tbody");

    var row = tbl_body.insertRow();
    var cell = row.insertCell();
    cell.appendChild(document.createTextNode("Version"));
    var cell = row.insertCell();
    cell.appendChild(document.createTextNode(data['version']['stage1']));
    var cell = row.insertCell();
    cell.appendChild(document.createTextNode(data['version']['stage2']));
    var cell = row.insertCell();
    cell.appendChild(document.createTextNode(data['version']['stage3']));

    var row = tbl_body.insertRow();
    var cell = row.insertCell();
    cell.appendChild(document.createTextNode("Updated"));
    var cell = row.insertCell();
    cell.appendChild(document.createTextNode(data['updated']['stage1']));
    var cell = row.insertCell();
    cell.appendChild(document.createTextNode(data['updated']['stage2']));
    var cell = row.insertCell();
    cell.appendChild(document.createTextNode(data['updated']['stage3']));

    var row = tbl_body.insertRow();
    var cell = row.insertCell();
    cell.appendChild(document.createTextNode("Exectuted"));
    var cell = row.insertCell();
    cell.appendChild(document.createTextNode(data['executed']['stage1']));
    var cell = row.insertCell();
    cell.appendChild(document.createTextNode(data['executed']['stage2']));
    var cell = row.insertCell();
    cell.appendChild(document.createTextNode(data['executed']['stage3']));


    $('#plnfo table').html("");
    $('#plnfo table').append(tbl_head);
    $('#plnfo table').append(tbl_body);

}
