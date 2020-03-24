$(document).ready(function() {
    var url = new URL(window.location);
    var params = new URLSearchParams(url.search);
    psr=params.get("psr")
    utc=params.get("utc");
    freq=params.get("freq");
    if (psr===null || utc==null || freq==null) {
        loadmenu();
    } else {
        freq = freq.replace(" ","+");
        psr = psr.replace(" ","+");
        loadpsr(psr,utc,freq);
    }
});

var root;
var imgsize;
var zoom;
var showplots;
var showtables;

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
'ped':    {'name': 'Pulse Energy Dist','have':false, 'zoomable':false, 'section': 'sum'},
'I_hist':  {'name': 'I Hist.','have':false, 'zoomable':false, 'section': 'sum'},
'pa_hist': {'name': 'PA Hist.','have':false, 'zoomable':false, 'section': 'sum'},
'autocorr':{'name': 'AutoCorr','have':false, 'zoomable':false, 'section': 'sum'},
'lrfs':    {'name': 'FlucSpec','have':false, 'zoomable':false, 'section': 'sum'},
'2dfs':    {'name': '2D-FlucSpec','have':false, 'zoomable':false, 'section': 'sum'},
};


function loadmenu_obs(psrname, obsn, tgt) {
    li=$("<a><div class='obsinfo_menu'><span class='utc'>"+obsn['utc']+"</span> <span class='freq'>"+obsn['bandname']+"</span> <span class='ver'>("+obsn['versions']+")</span> <span class='cal'>Cal: "+obsn['cal']+"</span></div></a>");
    li.attr('href',"?psr="+psrname+"&utc="+obsn['utc']+"&freq="+obsn['bandname']);


    var pl0=$("<div class='placeholder'></div>");
    var pl1=$("<div class='placeholder'></div>");
    var pl2=$("<div class='placeholder'></div>");
    var pl3=$("<div class='placeholder'></div>");
    var img3 = $('<img src='+obsn['firstplot']+'>');
    var img0 = $('<img src='+obsn['histplot']+'>');
    var img1 = $('<img src='+obsn['paplot']+'>');
    var img2 = $('<img src='+obsn['corplot']+'>');
    img0.addClass('tiny_sq');
    img1.addClass('tiny_sq');
    img2.addClass('tiny_sq');
    img3.addClass('tiny_sq');
    img0.hide()
    img1.hide()
    img2.hide()
    img3.hide()
    img0.on('load', function() {pl0.hide(); $(this).show();})
    img1.on('load', function() {pl1.hide(); $(this).show();})
    img2.on('load', function() {pl2.hide(); $(this).show();})
    img3.on('load', function() {pl3.hide(); $(this).show();})
    img0.appendTo(li);
    pl0.appendTo(li);
    img1.appendTo(li);
    pl1.appendTo(li);
    img2.appendTo(li);
    pl2.appendTo(li);
    img3.appendTo(li);
    pl3.appendTo(li);
    listitem = $("<li></li>")
    li.appendTo(listitem);
    listitem.appendTo(tgt);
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
            $("#pageroot").removeClass("superlong");
        });
    });
}

function setup_radio() {
    showtables=Cookies.get('showtables');
    try{
        showtables=JSON.parse(showtables);
    } catch (err) {
        showtables = {'plnfo':false, 'obsnfo':false};
    }
    $("#ctrl_tables input").removeAttr('checked');

    $(".infotable").hide();
    for (k in showtables) {
        if (showtables[k]) {
            var cb = $("#show_"+k);
            cb.prop('checked',true);
            $("#"+cb.attr('name')).show();
        }
    }
    $("#ctrl_tables input").on('change', function() {
        if(this.checked){
            showtables[this.name] = true;
            $("#"+this.name).show();
        } else {
            showtables[this.name] = false;
            $("#"+this.name).hide();
        }
        Cookies.set('showtables',JSON.stringify(showtables));
    });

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
    $('.imgcontainer').show();


    zoom=Cookies.get('zoom');
    if (zoom===undefined){
        zoom='zoom';
    }
    $("input[name=imgzoom]").removeAttr('checked');
    $("input[name=imgzoom][value="+zoom+"]").prop('checked',true);
    $("input[name=imgzoom]").on('change', function() {
        zoom=this.value;
        set_plot_shown();
    });


    showplots=Cookies.get('showplots');
    try{
        showplots=JSON.parse(showplots);
    } catch (err) {
        showplots = {'I':true, 'Fstack_I': true, 'pa_hist':true, 'I_hist':true, 'lrfs': true};
    }

    for (p in img_types ){
        if (img_types[p]['have']) {
            if (! (p in showplots)) {
                showplots[p] = false;
            }
            box=$('<input id="sel_'+p+'">');
            box.attr('name',p);
            box.attr('type','checkbox');
            box.prop('checked',showplots[p])
            box.on('change', function() {
                showplots[this.name] = $(this).is(':checked');
                set_plot_shown();
            });

            lab=$('<label>'+img_types[p]['name']+'</label>');
            lab.attr('for',"sel_"+p);
            sec = $('#ctrl_show_'+img_types[p]['section']);
            sec.append(box);
            sec.append(lab);
        }
    }


    set_plot_shown();

}

function set_plot_shown() {
    Cookies.set('zoom',zoom);
    Cookies.set('showplots',JSON.stringify(showplots));
    $("#plots .imgcontainer").hide();
    for (p in showplots) {
        if (showplots[p]) {
            $("#plots .imgcontainer.other."+p).show();
            $("#plots .imgcontainer."+zoom+"."+p).show();
        }
    }
}

function set_plot_size() {
    Cookies.set('imgsize',imgsize);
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
//    var str = JSON.stringify(data, null, 2)
    $('#content').hide();

    $('#psr').html(data['input_data']['psr']['name'])
    $('#utc').html(data['input_data']['utc'])

    var blocks=[]
    var plots=data['output_data']['plots']['zoom'];
    for (ktype in plots) {
        type=plots[ktype];
        if (ktype in img_types){
            for (kplot in type) {
                plot=type[kplot];
                var con = $('<div></div>');
                con.addClass('imgcontainer');
                var lab = $('<div>'+img_types[ktype]['name']+'</div>');
                lab.addClass('imglabel');
                var img = $('<img>');
                img.attr('src',root+plot);
                con.addClass(ktype);
                con.addClass('zoom');
                con.hide();
                img_types[ktype]['have']=true;
                con.append(img);
                con.append(lab);

                if (img_types[ktype]['section']=='block'){
                    while(blocks.length <= kplot){
                        blocks.push($("<div class='pulseblock'></div>"));
                    }
                    blocks[kplot].append(con);
                } else {
                    $('div#'+img_types[ktype]['section']).append(con);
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
                var con = $('<div></div>');
                con.addClass('imgcontainer');
                var lab = $('<div>'+img_types[ktype]['name']+'</div>');
                lab.addClass('imglabel');

                var img = $('<img>');
                img.attr('src',root+plot);
                con.addClass(ktype);
                con.addClass('full');
                con.hide();
                img_types[ktype]['have']=true;
                con.append(img);
                con.append(lab);
                if (img_types[ktype]['section']=='block'){
                    while(blocks.length <= kplot){
                        blocks.push($("<div class='pulseblock'></div>"));
                    }
                    blocks[kplot].append(con);
                } else {
                    $('div#'+img_types[ktype]['section']).append(con);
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
                var con = $('<div></div>');
                con.addClass('imgcontainer');
                var lab = $('<div>'+img_types[ktype]['name']+'</div>');
                lab.addClass('imglabel');

                var img = $('<img>');
                img.attr('src',root+plot);
                con.addClass(ktype);
                con.addClass('other')
                con.hide();
                img_types[ktype]['have']=true;
                con.append(img);
                con.append(lab);

                if (img_types[ktype]['section']=='block'){
                    while(blocks.length <= kplot){
                        blocks.push($("<div class='pulseblock'></div>"));
                    }
                    blocks[kplot].append(con);
                } else {
                    $('div#'+img_types[ktype]['section']).append(con);
                }
            }
        }
    }
    for (b in blocks){
        $('div#block').append(blocks[b]);
    }
    setup_radio();

    $('#ozstarpath').html(data['output_root'])
    var ln = $('<a>'+data['output_data']['plots']['dat']+'</a>')
    ln.attr('href',root+data['output_data']['plots']['dat']);
    ln.prop('download',data['output_data']['plots']['dat']);
    $('#numpydata').append(ln);
    make_plnfo_table(data);
    make_obsnfo_table(data);
    $('#content').show();
    $("#pageroot").removeClass("superlong");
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
    cell.appendChild(document.createTextNode(data['executed']['stage1'].substring(0,10)));
    var cell = row.insertCell();
    cell.appendChild(document.createTextNode(data['executed']['stage2'].substring(0,10)));
    var cell = row.insertCell();
    cell.appendChild(document.createTextNode(data['executed']['stage3'].substring(0,10)));


    var row = tbl_body.insertRow();
    var cell = row.insertCell();
    cell.appendChild(document.createTextNode("Calibration"));
    var cell = row.insertCell();
    cell.setAttribute('colspan',3);
    cell.appendChild(document.createTextNode(data['calibration']));

    var row = tbl_body.insertRow();
    var cell = row.insertCell();
    cell.appendChild(document.createTextNode("JonesFile"));
    var cell = row.insertCell();
    cell.setAttribute('colspan',3);
    cell.appendChild(document.createTextNode(data['jones']));


    var row = tbl_body.insertRow();
    var cell = row.insertCell();
    cell.appendChild(document.createTextNode("S/N"));
    var cell = row.insertCell();
    cell.setAttribute('colspan',3);
    cell.appendChild(document.createTextNode(parseFloat(data['snr']).toFixed(2)));

    var row = tbl_body.insertRow();
    var cell = row.insertCell();
    cell.appendChild(document.createTextNode("S/N per pulse"));
    var cell = row.insertCell();
    cell.setAttribute('colspan',3);
    cell.appendChild(document.createTextNode(parseFloat(data['snr_per_pulse']).toFixed(2)));


    var row = tbl_body.insertRow();
    var cell = row.insertCell();
    cell.appendChild(document.createTextNode("RM"));
    var cell = row.insertCell();
    cell.setAttribute('colspan',3);
    cell.appendChild(document.createTextNode(data['psr']['info']['rm'] + "  (Override:"+data['psr']['info']['rm_override']+")"));




    $('#plnfo table').append(tbl_head);
    $('#plnfo table').append(tbl_body);

}



function makerow(key, data, tbl_body) {
    var row = tbl_body.insertRow();
    var cell = row.insertCell();
    cell.appendChild(document.createTextNode(key));
    var cell = row.insertCell();
    cell.appendChild(document.createTextNode(data[key]));
}

function make_obsnfo_table(data) {
    var tbl_head = document.createElement("thead");

    var tbl_body = document.createElement("tbody");

    if ('header' in data['input_data'] ){
        makerow('SCHEDULE_BLOCK_ID',data['input_data']['header'],tbl_body);
    }

    $('#obsnfo table').append(tbl_head);
    $('#obsnfo table').append(tbl_body);

}
